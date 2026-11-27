from prefect import serve
from pipeline_prefect import all_flow, train_flow, evaluate_flow

if __name__ == "__main__":
    all_deployment = all_flow.to_deployment(
        name="ml-pipeline-all",
        cron="0 2 * * *",
        tags=["full-pipeline", "mlops"],
    )
    train_deployment = train_flow.to_deployment(
        name="ml-pipeline-train",
        cron="0 3 * * *",
        tags=["training", "mlops"],
    )
    evaluate_deployment = evaluate_flow.to_deployment(
        name="ml-pipeline-evaluate",
        cron="0 4 * * *",
        tags=["evaluation", "mlops"],
    )

    serve(all_deployment, train_deployment, evaluate_deployment)
