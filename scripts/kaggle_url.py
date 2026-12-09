# Print the signed (redirected) download URL for a Kaggle dataset.
import os, sys
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest
api = KaggleApi(); api.authenticate()
owner, slug = sys.argv[1].split("/")
with api.build_kaggle_client() as k:
    req = ApiDownloadDatasetRequest(); req.owner_slug = owner; req.dataset_slug = slug
    resp = k.datasets.dataset_api_client.download_dataset(req)
    print(resp.url)
    resp.close()
