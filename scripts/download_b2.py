import boto3
from botocore.exceptions import ClientError

import os
import sys
import yaml
import argparse

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))


os.environ['B2_KEY_ID']=''
os.environ['B2_KEY']=''

def Download_BlackBlaze_Data():

  # Read dataset from B2 bucket
  # 1. Fetch credentials securely from environment variables
  if "google.colab" in sys.modules:
    print('Running on google colab')
    from google.colab import userdata
    B2_KEY_ID = userdata.get("B2_KEY_ID")
    B2_APPLICATION_KEY = userdata.get("B2_KEY")
  else:
    B2_KEY_ID = os.environ.get("B2_KEY_ID")
    B2_APPLICATION_KEY = os.environ.get("B2_KEY")

  # Validate that secrets were successfully loaded
  if not B2_KEY_ID or not B2_APPLICATION_KEY:
      raise ValueError("Missing Backblaze credentials. Please check your environment secrets.")

  # 1. Define your Backblaze B2 credentials and endpoint
  # Note: Get your specific endpoint URL from your Backblaze B2 Bucket page (e.g., ://backblazeb2.com)
  B2_ENDPOINT_URL = "https://s3.us-east-005.backblazeb2.com"
  REGION_NAME = "us-east-005"
  BUCKET_NAME = "TS-001"

  # 3. Initialize the client using the custom endpoint and region
  s3_client = boto3.client(
      service_name="s3",
      endpoint_url=B2_ENDPOINT_URL,
      region_name=REGION_NAME,  # This stops the 'invalid endpoint' error
      aws_access_key_id=B2_KEY_ID,
      aws_secret_access_key=B2_APPLICATION_KEY,
  )

  try:
      print(f"Connecting to Backblaze B2 bucket: {BUCKET_NAME}...")
      response = s3_client.list_objects_v2(Bucket=BUCKET_NAME)

      if "Contents" in response:
          print("\nFiles found in bucket:")
          for obj in response["Contents"]:
              print(f" - {obj['Key']} ({obj['Size']} bytes)")
      else:
          print("\nBucket is empty, but authorization was successful!")

  except ClientError as e:
      print(f"\nAuthorization or connection failed: {e}")

  # 1. Define the file you want to download and where to save it
  #FILE_TO_DOWNLOAD = "test.txt"  # Replace with a file name from your list
  #LOCAL_DESTINATION = f"/tmp/{FILE_TO_DOWNLOAD}"  # Saves to the notebook's local storage
  FILE_TO_DOWNLOAD = "neutrino_data/dune_atmo_genie_300k_dcosines_angles.csv"
  LOCAL_DESTINATION = f"/tmp/dune_atmo_genie_300k_dcosines_angles.csv"  # Saves to the notebook's local storage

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

  if config['B2_Download']:
    Download_BlackBlaze_Data()

if __name__=="__main__"    :
  main()
