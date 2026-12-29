"""Channel-independent benchmark splits, in chronological order."""
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

FILES = {
    "ETTh1": "ETT-large/ETTh1.csv", "ETTh2": "ETT-large/ETTh2.csv",
    "ETTm1": "ETT-small/ETTm1.csv", "ETTm2": "ETT-small/ETTm2.csv",
    "Weather": "weather/weather.csv", "ECL": "electricity/electricity.csv",
    "Exchange": "exchange_rate/exchange_rate.csv",
}


class Windows(Dataset):
    def __init__(self, values, marks, length, horizon):
        self.values, self.marks = values, marks
        self.length, self.horizon = length, horizon
        self.count = len(values) - length - horizon + 1
        if self.count < 1:
            raise ValueError("Split too short for the requested input and forecast")

    def __len__(self):
        return self.values.shape[1] * self.count

    def __getitem__(self, index):
        channel, start = divmod(index, self.count)
        mid = start + self.length
        series = self.values[:, channel:channel + 1]
        return series[start:mid], self.marks[start:mid], series[mid:mid + self.horizon]


def splits(args):
    frame = pd.read_csv(args.root / FILES[args.data])
    date = pd.to_datetime(frame.pop("date")).dt
    if args.data.startswith("ETT"):
        month = 30 * 24 * (4 if args.data.startswith("ETTm") else 1)
        train, valid, end = 12 * month, 16 * month, 20 * month
        if len(frame) < end:
            raise ValueError("Expected at least 20 benchmark months of ETT data")
    else:
        end = len(frame)
        train, valid = int(end * .7), end - int(end * .2)
        if "OT" in frame:
            frame["OT"] = frame.pop("OT")

    fields = [date.year, date.month, date.day, date.weekday, date.hour, date.minute]
    if args.legacy_prompts:
        if args.data.startswith("ETTh"):
            fields = fields[:5]
        elif args.data.startswith("ETTm"):
            fields = fields[1:5] + [date.minute // 15]
        else:
            fields = fields[1:5]
    marks = torch.tensor(np.column_stack(fields), dtype=torch.float32)
    # Match the experiments: scale on the full training period before subsampling.
    scaler = StandardScaler().fit(frame.iloc[:train].values)
    values = torch.tensor(scaler.transform(frame.values), dtype=torch.float32)
    length = args.seq_len
    stop = length + (train - length) * args.percent // 100
    intervals = [(0, stop), (train - length, valid), (valid - length, end)]
    return [Windows(values[a:b], marks[a:b], length, args.pred_len) for a, b in intervals]
