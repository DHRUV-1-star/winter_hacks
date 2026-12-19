"""
aws_integration.py - AWS layer for the Crowd Management System.

Adds three optional, fail-safe AWS services on top of the local app:
1. Amazon S3       - incident snapshots + processed videos, presigned URLs
2. Amazon SNS      - crowd alerts to email/SMS subscribers
3. Amazon Bedrock  - plain-language incident summary from the alert log

If AWS is not configured (no env vars / no boto3), every function returns
None or False so the local application continues working normally.
"""

import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

log = logging.getLogger(__name__)


def _load_dotenv(env_path: str = ".env") -> None:
    """Load KEY=VALUE pairs from a local .env file without overriding existing env vars."""
    path = Path(env_path)
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, val)


_load_dotenv()

REGION = os.getenv("AWS_REGION", "ap-south-1")
S3_BUCKET = os.getenv("S3_BUCKET")
SNS_TOPIC_ARN = os.getenv("SNS_TOPIC_ARN")
BEDROCK_MODEL_ID = os.getenv("BEDROCK_MODEL_ID")

try:
    import boto3
    from botocore.exceptions import BotoCoreError, ClientError

    _HAS_BOTO3 = True
except ImportError:
    boto3 = None
    _HAS_BOTO3 = False
    log.warning("boto3 not installed - AWS features disabled (pip install boto3)")

_clients: Dict[str, Any] = {}


def _client(name: str) -> Any:
    """Lazily create and cache a boto3 client; return None if unavailable."""
    if not _HAS_BOTO3:
        return None
    if name not in _clients:
        try:
            _clients[name] = boto3.client(name, region_name=REGION)
        except Exception as exc:
            log.warning("Could not create AWS %s client: %s", name, exc)
            _clients[name] = None
    return _clients[name]


def aws_status() -> Dict[str, Any]:
    """Return active AWS service status for health checks and dashboards."""
    return {
        "boto3_installed": _HAS_BOTO3,
        "region": REGION,
        "s3": bool(S3_BUCKET and _client("s3")),
        "sns": bool(SNS_TOPIC_ARN and _client("sns")),
        "bedrock": bool(BEDROCK_MODEL_ID and _client("bedrock-runtime")),
    }


def upload_file(local_path: str, key_prefix: str = "incidents") -> Optional[str]:
    """Upload a local file to S3 and return a 24-hour presigned URL, or None."""
    if not S3_BUCKET:
        return None
    s3 = _client("s3")
    if s3 is None:
        return None

    path = Path(local_path)
    if not path.is_file():
        log.warning("S3 upload skipped, file not found: %s", path)
        return None

    stamp = datetime.now(timezone.utc).strftime("%Y/%m/%d")
    key = f"{key_prefix}/{stamp}/{path.name}"
    try:
        s3.upload_file(str(path), S3_BUCKET, key)
        url = s3.generate_presigned_url(
            "get_object",
            Params={"Bucket": S3_BUCKET, "Key": key},
            ExpiresIn=86400,
        )
        log.info("Uploaded %s to s3://%s/%s", path.name, S3_BUCKET, key)
        return url
    except Exception as exc:
        log.warning("S3 upload failed for %s: %s", path, exc)
        return None


def upload_snapshot(local_path: str) -> Optional[str]:
    """Upload an incident snapshot image; return presigned URL or None."""
    return upload_file(local_path, key_prefix="snapshots")


def upload_video(local_path: str) -> Optional[str]:
    """Upload a processed video; return presigned URL or None."""
    return upload_file(local_path, key_prefix="videos")


def send_alert(subject: str, message: str) -> bool:
    """Publish a crowd alert to the configured SNS topic."""
    if not SNS_TOPIC_ARN:
        return False
    sns = _client("sns")
    if sns is None:
        return False
    try:
        sns.publish(
            TopicArn=SNS_TOPIC_ARN,
            Subject=subject[:100],
            Message=message,
        )
        log.info("SNS alert sent: %s", subject)
        return True
    except (BotoCoreError, ClientError) as exc:
        log.warning("SNS publish failed: %s", exc)
        return False


def summarise_incident(alert_log: Any, max_tokens: int = 300) -> Optional[str]:
    """Generate a concise plain-language incident report using Amazon Bedrock."""
    if not BEDROCK_MODEL_ID:
        return None
    bedrock = _client("bedrock-runtime")
    if bedrock is None:
        return None

    if isinstance(alert_log, (list, tuple)):
        log_text = "\n".join(str(entry) for entry in alert_log)
    else:
        log_text = str(alert_log)

    prompt = (
        "You are writing an incident report for a crowd safety system. "
        "From the alert log below, write a concise summary (under 120 words) "
        "covering: what happened, where, peak crowd size/density, how long "
        "it lasted, and one recommended action. Plain language, no bullet "
        "points.\n\nAlert log:\n" + log_text
    )
    try:
        response = bedrock.converse(
            modelId=BEDROCK_MODEL_ID,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"maxTokens": max_tokens, "temperature": 0.3},
        )
        return response["output"]["message"]["content"][0]["text"].strip()
    except (BotoCoreError, ClientError, KeyError, IndexError) as exc:
        log.warning("Bedrock summary failed: %s", exc)
        return None


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("AWS status:", aws_status())
    if S3_BUCKET:
        print("S3 configured for bucket:", S3_BUCKET)
    if SNS_TOPIC_ARN:
        print("Sending test SNS alert...")
        print("Sent:", send_alert("CMS AWS test", "SNS wiring works."))
