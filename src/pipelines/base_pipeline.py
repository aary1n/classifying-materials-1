from src.data.preprocessor import DataPreprocessor

def load_data():
    prep = DataPreprocessor(...)
    return prep.process()

def train_model(model):
    # model.fit(X_train, y_train)
    # return model
    pass

def evaluate_model(model):
    # predictions, accuracy, f1, confusion matrix placeholder
    pass

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_data()
    # example placeholder: train_model(LogisticRegression())
    pass
