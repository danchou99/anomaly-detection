import numpy as np
import pandas as pd
import os

class PredictiveMaintenanceDataGenerator:
    """
    Generates synthetic multivariate sensor time-series data mimicking industrial machinery.
    Simulates:
    - Normal operation with baseline mean and variance.
    - Anomaly spikes (point anomalies).
    - Degradation (drift) leading to failure.
    - Labeled failure windows for predictive modeling.
    """
    def __init__(self, n_machines=20, min_cycle_len=500, max_cycle_len=2000, 
                 failure_window=50, anomaly_fraction=0.03, random_state=42):
        self.n_machines = n_machines
        self.min_cycle_len = min_cycle_len
        self.max_cycle_len = max_cycle_len
        self.failure_window = failure_window
        self.anomaly_fraction = anomaly_fraction
        self.random_state = random_state
        np.random.seed(self.random_state)
        
        # Baselines for features
        self.baselines = {
            'temperature': {'mean': 65.0, 'std': 2.0},
            'vibration': {'mean': 1.5, 'std': 0.2},
            'pressure': {'mean': 120.0, 'std': 5.0},
            'rpm': {'mean': 3000.0, 'std': 50.0},
            'current': {'mean': 15.0, 'std': 0.5},
            'voltage': {'mean': 220.0, 'std': 2.0}
        }

    def _generate_machine_data(self, machine_id, is_failure):
        cycle_len = np.random.randint(self.min_cycle_len, self.max_cycle_len)
        
        # Start time for the time-series
        start_time = pd.Timestamp('2026-01-01') + pd.Timedelta(days=np.random.randint(0, 30))
        timestamps = [start_time + pd.Timedelta(minutes=5 * i) for i in range(cycle_len)]
        
        data = {
            'timestamp': timestamps,
            'machine_id': [machine_id] * cycle_len, 
            'step': list(range(1, cycle_len + 1))
        }
        
        # 1. Base normal data
        for feature, params in self.baselines.items():
            data[feature] = np.random.normal(params['mean'], params['std'], cycle_len)
            
        df = pd.DataFrame(data)
        df['anomaly'] = 0
        df['failure_risk'] = 0
        
        # 2. Inject degradation if failure
        if is_failure:
            # Degrade temperature and vibration near the end of the machines cycle
            deg_start = max(0, cycle_len - np.random.randint(100, 300))
            deg_length = cycle_len - deg_start
            
            # Exponential degradation
            temp_deg = np.exp(np.linspace(0, 2, deg_length)) - 1
            vib_deg = np.exp(np.linspace(0, 1.5, deg_length)) - 1
            
            # Apply degradation
            df.loc[deg_start:, 'temperature'] += temp_deg * self.baselines['temperature']['std'] * 1.5
            df.loc[deg_start:, 'vibration'] += vib_deg * self.baselines['vibration']['std'] * 1.5
            
            # Label failure window (last N steps)
            fail_idx = max(0, cycle_len - self.failure_window)
            df.loc[fail_idx:, 'failure_risk'] = 1
            
            # Add structural anomalies during degradation
            anom_idx = np.random.choice(df.index[deg_start:], size=int(deg_length * 0.15), replace=False)
            df.loc[anom_idx, 'anomaly'] = 1
            
        # 3. Inject random spikes (point anomalies)
        # Limit to the normal phase to not overlap excessively with degradation
        normal_idx = df.index[df['failure_risk'] == 0]
        n_spikes = int(len(normal_idx) * self.anomaly_fraction)
        
        if n_spikes > 0:
            spike_idx = np.random.choice(normal_idx, size=n_spikes, replace=False)
            for idx in spike_idx:
                # Pick a random feature to spike
                feat = np.random.choice(list(self.baselines.keys()))
                multiplier = np.random.choice([3.0, 4.0, -3.0, -4.0])
                df.loc[idx, feat] += multiplier * self.baselines[feat]['std']
                df.loc[idx, 'anomaly'] = 1
            
        return df

    def generate(self):
        machine_dfs = []
        for m_id in range(1, self.n_machines + 1):
            # 70% of machines experience a run-to-failure cycle, 30% are censored / healthy
            is_failure = np.random.rand() < 0.7
            m_df = self._generate_machine_data(m_id, is_failure)
            machine_dfs.append(m_df)
            
        final_df = pd.concat(machine_dfs, ignore_index=True)
        return final_df

if __name__ == '__main__':
    generator = PredictiveMaintenanceDataGenerator()
    df = generator.generate()
    print(f"Generated {len(df)} rows of synthetic data.")
    print("Failure risk distribution:\n", df['failure_risk'].value_counts())
    print("Anomaly distribution:\n", df['anomaly'].value_counts())
    
    # Save to data/raw
    os.makedirs('data/raw', exist_ok=True)
    df.to_csv('data/raw/sensor_data.csv', index=False)
    print("Saved generated data to data/raw/sensor_data.csv")
