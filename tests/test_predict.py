from src.predict import predict


def test_predict_setosa():
    assert predict([5.1, 3.5, 1.4, 0.2]) == 0