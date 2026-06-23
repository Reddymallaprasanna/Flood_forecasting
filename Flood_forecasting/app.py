import os
import numpy as np
import pandas as pd
import tensorflow as tf
from flask import Flask, render_template, request
from sklearn.preprocessing import StandardScaler, LabelEncoder
import matplotlib.pyplot as plt
import random
import calendar

# ---------------- FLASK ----------------
app = Flask(__name__)

# ---------------- CONFIG ----------------
CSV_PATH = r"C:\Users\dell\Downloads\india_28_states_hydrology_2010_2020.csv"

STATE_COL = "state"
DATE_COL = "date"

FEATURES = [
    "rainfall_mm",
    "temperature_c",
    "soil_moisture_lvl1",
    "soil_moisture_lvl2",
    "soil_moisture_lvl3",
    "soil_moisture_lvl4"
]

TARGET = "streamflow_m3s"

SEQ_LEN = 7
CLIENT_MIN_SAMPLES = 50
ROUNDS = 5
LOCAL_EPOCHS = 2
CLIENT_FRACTION = 0.4
BATCH_SIZE = 16

GLOBAL_MODEL_PATH = "global_flood_model.h5"

np.random.seed(42)
random.seed(42)
tf.random.set_seed(42)

# ---------------- LOAD DATA ----------------
print("Loading dataset...")
df = pd.read_csv(CSV_PATH, parse_dates=[DATE_COL])
df = df.sort_values([STATE_COL, DATE_COL]).reset_index(drop=True)

print("Available states:", df[STATE_COL].unique())

# ---------------- CREATE RISK LABELS ----------------
q50 = df[TARGET].quantile(0.50)
q75 = df[TARGET].quantile(0.75)

def flow_to_label(v):
    if v <= q50:
        return "Low"
    elif v <= q75:
        return "Medium"
    else:
        return "High"

df["risk_label"] = df[TARGET].apply(flow_to_label)

le = LabelEncoder()
df["risk_label_enc"] = le.fit_transform(df["risk_label"])

# ---------------- CREATE SEQUENCES ----------------
def make_sequences(arr, seq_len):
    X, y = [], []
    for i in range(len(arr) - seq_len):
        X.append(arr[i:i+seq_len, :-1])
        y.append(arr[i+seq_len, -1])
    return np.array(X), np.array(y)

clients = {}
all_features = []

print("Preparing clients...")

for state, g in df.groupby(STATE_COL):

    g = g.dropna(subset=FEATURES + ["risk_label_enc"])
    arr = g[FEATURES + ["risk_label_enc"]].values

    if len(arr) < SEQ_LEN + CLIENT_MIN_SAMPLES:
        continue

    X, y = make_sequences(arr, SEQ_LEN)

    clients[state] = (X, y)
    all_features.append(X.reshape(-1, X.shape[2]))

    print(state, "samples:", len(y))

# ---------------- SCALER ----------------
print("Fitting scaler...")

scaler = StandardScaler().fit(np.vstack(all_features))

for state in clients:
    X, y = clients[state]
    X = scaler.transform(X.reshape(-1, X.shape[2])).reshape(X.shape)
    clients[state] = (X, y)

# ---------------- MODEL ----------------
num_classes = len(le.classes_)

def create_model():

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(SEQ_LEN, len(FEATURES))),
        tf.keras.layers.LSTM(128, return_sequences=True),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.LSTM(64),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model

# ---------------- FEDERATED TRAINING ----------------
if os.path.exists(GLOBAL_MODEL_PATH):

    print("Loading existing model...")
    global_model = tf.keras.models.load_model(GLOBAL_MODEL_PATH)

else:

    print("Starting Federated Training...")
    global_model = create_model()

    client_states = list(clients.keys())

    for rnd in range(ROUNDS):

        print("\nROUND", rnd+1)

        selected = random.sample(
            client_states,
            max(1, int(len(client_states) * CLIENT_FRACTION))
        )

        weights = []
        counts = []

        for state in selected:

            print("Training:", state)

            X, y = clients[state]

            local_model = create_model()
            local_model.set_weights(global_model.get_weights())

            local_model.fit(
                X,
                y,
                epochs=LOCAL_EPOCHS,
                batch_size=BATCH_SIZE,
                verbose=0
            )

            weights.append(local_model.get_weights())
            counts.append(len(y))

        # ---------- FEDAVG ----------
        new_weights = []
        total = sum(counts)

        for layer in range(len(weights[0])):

            avg = sum(
                weights[i][layer] * (counts[i] / total)
                for i in range(len(weights))
            )

            new_weights.append(avg)

        global_model.set_weights(new_weights)

        print("Round", rnd+1, "completed")

    global_model.save(GLOBAL_MODEL_PATH)
    print("Model Saved")

# ---------------- PREDICT FUNCTION ----------------
def predict_year(state, year):

    sdf = df[df[STATE_COL].str.lower() == state.lower()]

    if len(sdf) < SEQ_LEN:
        return None, None, None, None

    sdf = sdf.sort_values(DATE_COL)

    state_q50 = sdf[TARGET].quantile(0.50)
    state_q75 = sdf[TARGET].quantile(0.75)

    last_seq = sdf.tail(SEQ_LEN)[FEATURES].values
    last_seq = scaler.transform(last_seq)
    last_seq = last_seq.reshape(1, SEQ_LEN, len(FEATURES))

    months = []
    risks = []
    probs_list = []
    flows = []

    for m in range(1, 13):

        pred = global_model.predict(last_seq, verbose=0)[0]
        idx = np.argmax(pred)

        label = le.inverse_transform([idx])[0]

        months.append(calendar.month_name[m])
        risks.append(label)
        probs_list.append(pred)

        flow = pred[2]*state_q75 + pred[1]*state_q50
        flows.append(flow)

        # update sequence
        new_row = last_seq[0, -1, :]
        last_seq = np.roll(last_seq, -1, axis=1)
        last_seq[0, -1, :] = new_row

    return months, risks, probs_list, flows

# ---------------- ROUTE ----------------
@app.route("/", methods=["GET", "POST"])
def index():

    if request.method == "POST":

        state = request.form["state"]
        year = int(request.form["year"])

        months, risks, probs_list, flows = predict_year(state, year)

        if months is None:
            return "State not found in dataset"

        print("\nPrediction Results\n")

        for m, r, f in zip(months, risks, flows):
            print(m, "→", r, "| Flow:", round(f,2))

        # -------- STREAMFLOW GRAPH --------
        plt.figure(figsize=(12,5))
        plt.plot(months, flows, marker='o')
        plt.title(f"Predicted Streamflow {state} ({year})")
        plt.xlabel("Months")
        plt.ylabel("Streamflow")
        plt.grid()
        plt.show()

        # -------- PROBABILITY GRAPH --------
        low_probs = [p[le.transform(['Low'])[0]] for p in probs_list]
        med_probs = [p[le.transform(['Medium'])[0]] for p in probs_list]
        high_probs = [p[le.transform(['High'])[0]] for p in probs_list]

        plt.figure(figsize=(12,5))

        plt.plot(months, low_probs, marker='o', label="Low", color="green")
        plt.plot(months, med_probs, marker='o', label="Medium", color="orange")
        plt.plot(months, high_probs, marker='o', label="High", color="red")

        plt.title(f"Flood Risk Probability {state} ({year})")

        plt.xlabel("Months")
        plt.ylabel("Probability")

        plt.legend()
        plt.grid()
        plt.show()

        return "Prediction complete. Check console and graphs."

    return render_template("index.html")

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)