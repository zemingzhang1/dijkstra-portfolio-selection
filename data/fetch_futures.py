import yfinance as yf
TICKERS = {"ZC=F":"Corn","ZS=F":"Soybeans","ZR=F":"Rough rice","ZW=F":"Wheat (Chicago)","KE=F":"Wheat (KC HRW)",
           "ZM=F":"Soybean meal","ZL=F":"Soybean oil","ZO=F":"Oats","CL=F":"Crude oil (WTI)","NG=F":"Natural gas"}
df = yf.download(list(TICKERS), period="1y", interval="1d", auto_adjust=False, progress=False)["Close"]
df = df.rename(columns=TICKERS)
df.to_csv("futures_1y_close.csv")
print(df.shape, df.index.min().date(), df.index.max().date())
print(df.notna().sum())
