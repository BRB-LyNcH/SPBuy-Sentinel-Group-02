FROM python:3.12-slim

# Set this to the SAME version the team trains with (pip show mlflow) to avoid client/server mismatch
ARG MLFLOW_VERSION=3.18.0
# pymysql -> MySQL backend store on RDS; boto3 -> S3 artifact store
RUN pip install --no-cache-dir "mlflow${MLFLOW_VERSION:+==$MLFLOW_VERSION}" pymysql boto3 cryptography

WORKDIR /mlflow
EXPOSE 5000

# State lives OUTSIDE the container, so terminating/recreating the Beanstalk environment loses nothing:
#   run metadata + model registry -> RDS MySQL   (MLFLOW_BACKEND_STORE_URI)
#   model files / artifacts       -> S3          (MLFLOW_ARTIFACTS_DESTINATION)
# --serve-artifacts: clients upload artifacts through the server, so teammates need no AWS keys.
# Values come from Beanstalk "Environment properties" (never hard-coded).
CMD ["sh", "-c", "mlflow server --host 0.0.0.0 --port 5000 \
  --backend-store-uri \"$MLFLOW_BACKEND_STORE_URI\" \
  --artifacts-destination \"$MLFLOW_ARTIFACTS_DESTINATION\" \
  --serve-artifacts \
  --allowed-hosts \"${MLFLOW_ALLOWED_HOSTS:-*}\" \
  --cors-allowed-origins \"${MLFLOW_CORS_ORIGINS:-*}\""]