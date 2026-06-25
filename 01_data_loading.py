import pandas as pd

# Load reference, sensor, and duplicate reference files
ref = pd.read_csv('QUANT_Reference_hourly.csv')
sen = pd.read_csv('QUANT_SensorSystems_hourly.csv')
dup = pd.read_csv('QUANT_DuplicateRef_hourly.csv')

# Parse timestamps with UTC timezone
ref['time'] = pd.to_datetime(ref['time'], utc=True)
sen['time'] = pd.to_datetime(sen['time'], utc=True)
dup['time'] = pd.to_datetime(dup['time'], utc=True)

print(f"Reference rows: {len(ref)}")
print(f"Sensor rows: {len(sen)}")
print(f"Duplicate reference rows: {len(dup)}")
