import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import aws_cdk as cdk
from aws_cdk.assertions import Template, Match
from infra.stack import RagStack

app = cdk.App()
os.chdir(os.path.join(os.path.dirname(__file__), ".."))
T = Template.from_stack(RagStack(app, "Test", env=cdk.Environment(region="us-east-1")))


def test_bucket_is_private_and_encrypted():
    T.has_resource_properties("AWS::S3::Bucket", {
        "PublicAccessBlockConfiguration": {"BlockPublicAcls": True, "RestrictPublicBuckets": True},
        "BucketEncryption": Match.any_value()})


def test_api_requires_key_and_is_throttled():
    T.has_resource_properties("AWS::ApiGateway::Method", {"HttpMethod": "POST", "ApiKeyRequired": True})
    T.has_resource_properties("AWS::ApiGateway::UsagePlan", {"Throttle": {"RateLimit": 2, "BurstLimit": 5}})


def test_bedrock_access_scoped_to_two_models():
    T.has_resource_properties("AWS::IAM::Policy", {"PolicyDocument": {"Statement": Match.array_with([
        Match.object_like({"Action": "bedrock:InvokeModel", "Resource": Match.array_with([
            Match.string_like_regexp("titan-embed"),
            Match.object_like({"Fn::Join": Match.array_with([Match.array_with([Match.string_like_regexp("inference-profile/us.amazon.nova-micro-v1:0")])])}),
            Match.string_like_regexp("foundation-model/amazon.nova-micro-v1:0")])})])}})
