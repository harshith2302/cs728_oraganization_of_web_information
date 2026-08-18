import sklearn_crfsuite
from sklearn_crfsuite import metrics
from datasets import load_dataset
from collections import Counter


#load Dataset
def load_conll_data():
    dataset = load_dataset("conll2003")
    return dataset


#feature enginneering 
def word2features(sentence, i):
    word = sentence[i]

    features = {
        "bias": 1.0,
        "word.lower()": word.lower(),

        # Sub-word features
        "word[-3:]": word[-3:],
        "word[-2:]": word[-2:],
        "word[:2]": word[:2],
        "word[:3]": word[:3],

        # Shape features
        "word.isupper()": word.isupper(),
        "word.istitle()": word.istitle(),
        "word.isdigit()": word.isdigit(),
    }

    # Previous word
    if i > 0:
        prev_word = sentence[i - 1]
        features.update({
            "-1:word.lower()": prev_word.lower(),
            "-1:word.istitle()": prev_word.istitle(),
            "-1:word.isupper()": prev_word.isupper(),
        })
    else:
        features["BOS"] = True

    # Next word
    if i < len(sentence) - 1:
        next_word = sentence[i + 1]
        features.update({
            "+1:word.lower()": next_word.lower(),
            "+1:word.istitle()": next_word.istitle(),
            "+1:word.isupper()": next_word.isupper(),
        })
    else:
        features["EOS"] = True

    return features


def sentence2features(sentence):
    return [word2features(sentence, i) for i in range(len(sentence))]


#Data preparation 
def prepare_data(dataset_split, dataset_features):
    tag_names = dataset_features["ner_tags"].feature.names

    X = [sentence2features(example["tokens"]) for example in dataset_split]
    y = [[tag_names[label_id] for label_id in example["ner_tags"]]
         for example in dataset_split]

    return X, y


#training model
def train_model(X_train, y_train):

    model = sklearn_crfsuite.CRF(
        algorithm="lbfgs",
        c1=0.1,
        c2=0.1,
        max_iterations=100,
        all_possible_transitions=True
    )

    model.fit(X_train, y_train)

    return model

#evaluating model
def evaluate_model(model,X_test,y_test):
    predictions = model.predict(X_test)

    print("Test Set Performance:\n")
    print(metrics.flat_classification_report(y_test, predictions, digits=3))

    macro = metrics.flat_f1_score(y_test, predictions, average="macro")
    accuracy = metrics.flat_accuracy_score(y_test, predictions)

    print("Macro-F1:", macro)
    print("Token Accuracy:", accuracy)

    return predictions

#top features 
def get_top_features(model, top_k=20):
    print("\nTop Learned Features:\n")

    sorted_features = sorted(
        model.state_features_.items(),
        key=lambda x: x[1],
        reverse=True
    )

    for (feature, label), weight in sorted_features[:top_k]:
        print(f"{feature}  --->  {label}  (weight={weight:.4f})")




def main():

    dataset = load_conll_data()

    train_data = dataset["train"]
    test_data = dataset["test"]


    X_train, y_train = prepare_data(train_data, dataset["train"].features)
    X_test, y_test = prepare_data(test_data, dataset["test"].features)

    crf_model = train_model(X_train, y_train)
    evaluate_model(crf_model,X_test,y_test)
    get_top_features(crf_model)


if __name__ == "__main__":
    main()
