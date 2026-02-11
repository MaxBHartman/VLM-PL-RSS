import kagglehub
def download_SatSOT_OBB():
    path = kagglehub.dataset_download("lizilong1993/satsot-obb-version")
    print("Dataset saved to: ", path)


if __name__ == "__main__":
    download_SatSOT_OBB()