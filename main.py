
import argparse

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model
)


def main():

    parser = argparse.ArgumentParser(
        description="Customer Churn Prediction Pipeline"
    )

    parser.add_argument(
        "--action",
        choices=["train", "evaluate"],
        default="train"
    )

    parser.add_argument(
        "--data",
        default="data/Churn_Modelling.csv"
    )

    args = parser.parse_args()

    # Prepare data
    X_train, X_test, y_train, y_test = prepare_data(args.data)

    if args.action == "train":

        print("Training Random Forest model...")

        model = train_model(X_train, y_train)

        evaluate_model(model, X_test, y_test)

        save_model(model)

    elif args.action == "evaluate":

        print("Loading saved model...")

        model = load_model()

        evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    main()
