import sys
import joblib


def predict(values):
    model = joblib.load("models/iris.joblib")
    return int(model.predict([values])[0])


if __name__ == "__main__":
    values = [float(v) for v in sys.argv[1:5]]
    print(predict(values))