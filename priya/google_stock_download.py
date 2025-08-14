import yfinance as yf

# Download last 10 years of Google stock prices
df = yf.download("GOOGL", start="2015-01-01", end="2025-01-01")

# Save to CSV file
df.to_csv("google_stock.csv")

print("Dataset saved as google_stock.csv")
