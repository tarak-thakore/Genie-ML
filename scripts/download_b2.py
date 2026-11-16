import boto3
from botocore.exceptions import ClientError
from botocore.client import Config

import os
import sys
import yaml
import argparse
from dotenv import load_dotenv

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))

def Download_BlackBlaze_Data():

  load_dotenv()

   # 2. Retrieve and strip any accidental quotes or trailing whitespace/newlines
  B2_KEY_ID = (os.environ.get("B2_KEY_ID") or "").strip().strip("'\"")
  B2_APPLICATION_KEY = (os.environ.get("B2_KEY") or "").strip().strip("'\"")
    
  if not B2_KEY_ID or not B2_APPLICATION_KEY:
      raise ValueError("Missing Backblaze credentials. Ensure B2_KEY_ID and B2_KEY are set.")

  # Debug check: Verify lengths without exposing your secret key
  # Standard Backblaze Key ID = 25 chars | Application Key = 31 chars
  print(f"Loaded Key ID: {B2_KEY_ID} (Length: {len(B2_KEY_ID)})")
  print(f"Loaded App Key Length: {len(B2_APPLICATION_KEY)}")

  B2_ENDPOINT_URL = "https://s3.us-east-005.backblazeb2.com"
  REGION_NAME = "us-east-005"
  BUCKET_NAME = "TS-001"
  
  s3_client = boto3.client(
      service_name="s3",
      endpoint_url=B2_ENDPOINT_URL,
      region_name=REGION_NAME,
      aws_access_key_id=B2_KEY_ID,
      aws_secret_access_key=B2_APPLICATION_KEY)
    
  try:
      print(f"Connecting to Backblaze B2 bucket: {BUCKET_NAME}...")
      response = s3_client.list_objects_v2(Bucket=BUCKET_NAME)
  except ClientError as e:
      print(f"\nAuthorization or connection failed: {e}")

  FILE_TO_DOWNLOAD = "neutrino_data/dune_atmo_genie_300k_dcosines_angles.csv.tar.gz"
  LOCAL_DESTINATION = f"/tmp/dune_atmo_genie_300k_dcosines_angles.csv.tar.gz"  # Saves to the notebook's local storage

  try:
    print(f"Downloading '{FILE_TO_DOWNLOAD}' from bucket '{BUCKET_NAME}'...")

    # 2. Execute the download
    s3_client.download_file(
      Bucket=BUCKET_NAME,
      Key=FILE_TO_DOWNLOAD,
      Filename=LOCAL_DESTINATION
    )

    print(f"Download complete! Saved to: {LOCAL_DESTINATION}")
    print(f"File size on disk: {os.path.getsize(LOCAL_DESTINATION)} bytes")

  except Exception as e:
      print(f"Download failed: {e}")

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
