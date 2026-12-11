"""AWS CDK stack: S3 knowledge base, ingest and ask Lambdas, API Gateway, least-privilege IAM."""
from aws_cdk import (
    Stack, Duration, RemovalPolicy, CfnOutput,
    aws_s3 as s3, aws_lambda as lambda_, aws_apigateway as apigw,
    aws_iam as iam, aws_s3_notifications as s3n, aws_s3_deployment as s3deploy, aws_logs as logs,
)
from constructs import Construct

EMBED_MODEL = "amazon.titan-embed-text-v2:0"
# Amazon Nova Micro through the US cross-region inference profile (available on AWS free plan accounts).
# Override at deploy time, for example:  cdk deploy -c chatModel=us.anthropic.claude-haiku-5-5
DEFAULT_CHAT_MODEL = "us.amazon.nova-micro-v1:0"
DEFAULT_MIN_SCORE = 0.17   # tuned on live Titan V2 scores (see README, Evaluation)
GEO_PREFIXES = ("us.", "eu.", "apac.", "global.")


class RagStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        bucket = s3.Bucket(
            self, "KnowledgeBase",
            encryption=s3.BucketEncryption.S3_MANAGED,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            enforce_ssl=True,
            versioned=True,
            removal_policy=RemovalPolicy.DESTROY,
            auto_delete_objects=True,
        )

        chat_model = self.node.try_get_context("chatModel") or DEFAULT_CHAT_MODEL
        min_score = str(self.node.try_get_context("minScore") or DEFAULT_MIN_SCORE)
        env = {"KB_BUCKET": bucket.bucket_name, "EMBED_MODEL_ID": EMBED_MODEL,
               "CHAT_MODEL_ID": chat_model, "MIN_SCORE": min_score}
        code = lambda_.Code.from_asset("lambda")
        common = dict(runtime=lambda_.Runtime.PYTHON_3_12, code=code, environment=env, memory_size=512)
        log_group = lambda name: logs.LogGroup(self, f"{name}Logs", retention=logs.RetentionDays.ONE_WEEK,
                                               removal_policy=RemovalPolicy.DESTROY)

        ingest_fn = lambda_.Function(self, "IngestFn", handler="handlers.ingest_handler",
                                     timeout=Duration.minutes(5), log_group=log_group("Ingest"), **common)
        ask_fn = lambda_.Function(self, "AskFn", handler="handlers.ask_handler",
                                  timeout=Duration.seconds(30), log_group=log_group("Ask"), **common)

        # least privilege: each function gets only what it needs
        bucket.grant_read_write(ingest_fn)
        bucket.grant_read(ask_fn)
        model_arn = lambda m, region=None: f"arn:aws:bedrock:{region or self.region}::foundation-model/{m}"
        chat_resources = [model_arn(chat_model)]
        if chat_model.startswith(GEO_PREFIXES):
            # a cross-region profile routes to the same model in several regions: allow the
            # profile itself plus that one model (and nothing else) in any region it routes to
            base_model = chat_model.split(".", 1)[1]
            chat_resources = [f"arn:aws:bedrock:{self.region}:{self.account}:inference-profile/{chat_model}",
                              model_arn(base_model, "*")]
        ingest_fn.add_to_role_policy(iam.PolicyStatement(
            actions=["bedrock:InvokeModel"], resources=[model_arn(EMBED_MODEL)]))
        ask_fn.add_to_role_policy(iam.PolicyStatement(
            actions=["bedrock:InvokeModel"], resources=[model_arn(EMBED_MODEL)] + chat_resources))

        # re-index whenever a document is added under docs/
        bucket.add_event_notification(s3.EventType.OBJECT_CREATED, s3n.LambdaDestination(ingest_fn),
                                      s3.NotificationKeyFilter(prefix="docs/"))

        # upload the starter knowledge base
        s3deploy.BucketDeployment(self, "SeedDocs", sources=[s3deploy.Source.asset("docs")],
                                  destination_bucket=bucket, destination_key_prefix="docs/")

        # API with an API key and throttling so the public endpoint can't run up a bill
        api = apigw.RestApi(self, "RagApi", rest_api_name="brightline-rag",
                            deploy_options=apigw.StageOptions(throttling_rate_limit=2, throttling_burst_limit=5))
        ask = api.root.add_resource("ask")
        ask.add_method("POST", apigw.LambdaIntegration(ask_fn), api_key_required=True)
        key = api.add_api_key("RagKey")
        plan = api.add_usage_plan("RagPlan", throttle=apigw.ThrottleSettings(rate_limit=2, burst_limit=5),
                                  quota=apigw.QuotaSettings(limit=500, period=apigw.Period.DAY))
        plan.add_api_key(key)
        plan.add_api_stage(stage=api.deployment_stage)

        CfnOutput(self, "AskUrl", value=f"{api.url}ask")
        CfnOutput(self, "ApiKeyId", value=key.key_id)
        CfnOutput(self, "BucketName", value=bucket.bucket_name)
