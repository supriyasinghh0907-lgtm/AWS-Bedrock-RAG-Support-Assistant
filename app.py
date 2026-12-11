#!/usr/bin/env python3
import aws_cdk as cdk
from infra.stack import RagStack

app = cdk.App()
RagStack(app, "BrightlineRagStack", env=cdk.Environment(region="us-east-1"))
app.synth()
