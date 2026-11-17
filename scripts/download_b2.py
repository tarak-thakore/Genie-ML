import boto3
from botocore.exceptions import ClientError
from botocore.client import Config

import os
import sys
import yaml
import argparse
from dotenv import load_dotenv
import tarfile
import tempfile

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))

def Download_BlackBlaze_Data():

  parser = argparse.ArgumentParser(description='Train Neutrino Transformer Model')
  parser.add_argument('--config', type=str, default='./config/config.yaml',
      help='Path to the YAML configuration file (default: ./config/config.yaml)')
  args = parser.parse_args()
  with open(args.config, 'r') as f:
    config = yaml.safe_load(f)

  data_dir = config["Data_DIR"] if config.get("using_colab", False) else config.get("CLOUD_DATA_DIR", "./data/")
  os.makedirs(data_dir, exist_ok=True)

  final_csv_path = os.path.join(data_dir, config["CSVFILE"])

  if os.path.exists(final_csv_path):
    size_mb = os.path.getsize(final_csv_path) / (1024 * 1024)
    print(f"Dataset already available at: {final_csv_path} ({size_mb:.2f} MB). Skipping download.")
    return final_csv_path

  if not config.get("B2_Download", False):
    raise FileNotFoundError(f"Dataset not found at {final_csv_path} and B2_Download is disabled.")

  load_dotenv()

   # 2. Retrieve and strip any accidental quotes or trailing whitespace/newlines
  B2_KEY_ID = (os.environ.get("B2_KEY_ID") or "").strip().strip("'\"")
  B2_APPLICATION_KEY = (os.environ.get("B2_KEY") or "").strip().strip("'\"")
    
  if not B2_KEY_ID or not B2_APPLICATION_KEY:
      raise ValueError("Missing Backblaze credentials. Ensure B2_KEY_ID and B2_KEY are set.")

  endpoint_url = config["B2_ENDPOINT_URL"]
  region_name = config["B2_REGION_NAME"]
  bucket_name = config["B2_BUCKET_NAME"]
  archive_key = config["B2_ARCHIVE_FILE"]
  
  #output file
  # Uses OS-agnostic temporary directory (/tmp on Linux, AppData\Local\Temp on Windows)
  archive_filename = os.path.basename(archive_key)
  temp_archive_path = os.path.join(tempfile.gettempdir(), archive_filename)

  print(archive_key)
  print(temp_archive_path)

  b2_config = Config(
      signature_version="s3v4",
      s3={"addressing_style": "path"},
      request_checksum_calculation="when_required",
      response_checksum_validation="when_required"
  )

  s3_client = boto3.client(
      service_name="s3",
      endpoint_url=endpoint_url,
      region_name=region_name,
      aws_access_key_id=B2_KEY_ID,
      aws_secret_access_key=B2_APPLICATION_KEY,
      #config=b2_config
  )

  try:
    print(f"Downloading '{archive_key}' from Backblaze bucket '{bucket_name}'...")
    s3_client.download_file(
        Bucket=bucket_name,
        Key=archive_key,
        Filename=temp_archive_path
    )

    print(f"Extracting '{temp_archive_path}' into '{data_dir}'...")
    with tarfile.open(temp_archive_path, "r:gz") as tar:
      tar.extractall(path=data_dir, filter="data")

    if not os.path.exists(final_csv_path):
      raise FileNotFoundError(f"Extracted archive, but '{config['CSVFILE']}' was not found at {final_csv_path}.")

    size_mb = os.path.getsize(final_csv_path) / (1024 * 1024)
    print(f"Dataset ready at: {final_csv_path} ({size_mb:.2f} MB)")
    return final_csv_path

  except ClientError as e:
    print(f"Backblaze download failed: {e}")
    raise
 
def main():
  parser = argparse.ArgumentParser(description='Train Neutrino Transformer Model')
  parser.add_argument('--config', type=str, default='./config/config.yaml',
                      help='Path to the YAML configuration file (default: ./config/config.yaml)')
  args = parser.parse_args()
  with open(args.config, 'r') as f:
    config = yaml.safe_load(f)

  Download_BlackBlaze_Data()

if __name__=="__main__"    :
  main()
