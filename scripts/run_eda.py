from ser.data.splits import OUT, encode, environment, training
from ser.eda.statistics import collect
from ser.eda.visualization import figures

if __name__ == "__main__":
    rows, lock = training()
    summary, obs, signals = collect(rows)
    summary["environment"] = environment()
    summary["train_sha256"] = lock["hashes"]["train"]
    summary["figures"] = figures(summary, obs, signals, lock, OUT / "figures")
    (OUT / "summary.json").write_bytes(encode(summary))
    print(summary["n"], "training recordings", len(summary["figures"]), "figures")
