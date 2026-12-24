"""Download the SoccerNet-Tracking dataset (public, no NDA needed for tracking)."""
from SoccerNet.Downloader import SoccerNetDownloader

dl = SoccerNetDownloader(LocalDirectory="data/SoccerNet")
dl.downloadDataTask(task="tracking", split=["train", "test"])
print("DONE")
