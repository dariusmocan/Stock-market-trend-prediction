import pandas as pd
import glob

class DataLoader:
    def __innit__(self, etfs = "../data/etfs", stocks =  "../data/stocks"):
        self.etfs = etfs
        self.stocks = stocks

    def load_asset(self, asset, folder):
        df = pd.read_csv(f"../data/{folder}/{asset}.csv")
        df["asset"] = asset
        return df
    
    def load_all(self, folder):
        files = glob.glob(f"../data/{folder}/*.csv")
        dfs = []

        for f in files:
            asset = f.split("/")[-1].replace(".csv","")
            df = pd.read_csv(f)
            df["asset"] = asset
            dfs.append(self.process(df))
        
        return pd.concat(dfs,ignore_index=True)
    
    def process(self, df):
        """Feature engineering for ML."""
        df["Return"] = df["Close"].pct_change()
        df["MA5"] = df["Close"].rolling(5).mean()
        df["MA10"] = df["Close"].rolling(10).mean()
        df["Volatility"] = df["Return"].rolling(10).std()
        df["Target"] = df["Close"].shift(-1)
        df = df.dropna()
        return df


