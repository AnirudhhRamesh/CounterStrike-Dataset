"""Share S3 path parsing and AWS error checks across workers."""

from urllib.parse import urlparse


def parse_s3_uri(uri):
    """Separate an S3 URI into its bucket and object key."""
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError("Use an s3://bucket/prefix URI")
    return parsed.netloc, parsed.path.lstrip("/")


def aws_error_code(error):
    """Read the service error code when AWS returns one."""
    return str(getattr(error, "response", {}).get("Error", {}).get("Code", ""))


def is_missing_s3_object(error):
    """Recognize missing files from S3 reads and metadata requests."""
    return aws_error_code(error) in ("404", "NoSuchKey", "NotFound")
