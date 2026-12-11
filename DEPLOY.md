# Deploy Guide (about 30 minutes, AWS CloudShell, no installs on your laptop)

Expected cost: a few cents for Bedrock calls; Lambda, API Gateway, and S3 usage stays within the free tier for this project. Run `cdk destroy` at the end.

## 1. Check the Bedrock models
1. Sign in to the AWS console and set the region (top right) to **US East (N. Virginia) us-east-1**.
2. Open **Amazon Bedrock**, then the **Model catalog**.
3. Confirm **Titan Text Embeddings V2** (Amazon) and **Claude Haiku 5.5** (Anthropic) are listed. Haiku 5.5 runs in us-east-1 through the US cross-region inference profile `us.anthropic.claude-haiku-5-5`, which the stack uses by default.
4. On the Haiku 5.5 page, check **Usage limits**. If tokens per minute shows **0** for your account, either request an increase in **Service Quotas** or deploy with a different model, for example: `cdk deploy -c chatModel=us.amazon.nova-micro-v1:0`.

## 2. Open CloudShell and upload the project
1. Click the **CloudShell** icon (a small terminal icon at the top of the console).
2. Click **Actions**, then **Upload file**, and upload `AWS_Bedrock_RAG_Support_Assistant.zip`.
3. Run:
```bash
unzip -q AWS_Bedrock_RAG_Support_Assistant.zip && cd awsrag
pip install -q -r requirements.txt -r requirements-dev.txt
python -m pytest -q tests
```
All 15 tests should pass.

## 3. Deploy
```bash
npm install -g aws-cdk
cdk bootstrap
cdk deploy --require-approval never
```
When it finishes, copy the 3 **Outputs**: `AskUrl`, `ApiKeyId`, and `BucketName`.

## 4. Get your API key and ask a question
```bash
export URL=<paste AskUrl>
export KEY=$(aws apigateway get-api-key --api-key <paste ApiKeyId> --include-value --query value --output text)
curl -s -X POST "$URL" -H "x-api-key: $KEY" -H "Content-Type: application/json" \
  -d '{"question": "How much does a diagnostic visit cost?"}'
```
You should get an answer with a cited source (`04_pricing.md`). The first call can take a few seconds while the index loads.

## 5. Run the live evaluation and save the numbers
```bash
python eval/run_eval.py --live --url "$URL" --key "$KEY"
```
Save the last block (accuracy and latency). These are your real numbers for the README and resume.

## 6. Screenshots for the repo
Take screenshots of: the CloudFormation stack (CREATE_COMPLETE), the curl answer, the live evaluation output, and a CloudWatch log line from the ask Lambda. Put them in a `screenshots/` folder.

## 7. Tear down
```bash
cdk destroy --force
```
