# -*- coding: utf-8 -*-
"""
Final Consolidated Script for Intelligent Energy Management System
Description: This script loads and preprocesses EMS data, trains or loads an LSTM
             model for state prediction, and uses a Fuzzy-Genetic Algorithm to
             optimize energy dispatch for both cost and battery health.
"""

# =============================================================================
# Part 1: Data Loading, Initialization, and Preprocessing
# =============================================================================
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import os

# --- Parameters ---
# File path
file_path = r"C:\Users\avshi\OneDrive\Desktop\Deep_FLC-main(1st)\Deep_FLC-main\EMSmerged.csv" # Assumes the CSV is in the same folder as the script

# Battery system parameters
Battery_Capacity = 4500
Battery_Capacity_kWh = Battery_Capacity * 3.6 / 1000
SOC_init = 50
Battery_temp_init = 25
SOH_init = 100
Critical_temp = 60
Charging_efficiency = 0.95
Discharging_efficiency = 0.9
Cost_per_kWh = 0.20
Ambient_temperature = 25
degradation_factor = 0.005
thermal_resistance = 0.5

# --- Data Loading and Cleaning ---
try:
    data = pd.read_csv(file_path)
    print("Dataset successfully loaded.")
except FileNotFoundError:
    raise FileNotFoundError(f"File not found at: {file_path}")

data.columns = [col.strip().replace('\ufeff', '') for col in data.columns]
required_columns = ['P_LD', 'P1 (PV_LD)', 'P4 (BAT_LD)', 'P3 (PV_BAT)', 'SOC', 'SOH', 'Temp']
missing_cols = [col for col in required_columns if col not in data.columns]
if missing_cols:
    raise ValueError(f"Missing columns in CSV: {missing_cols}")

for col in required_columns:
    data[col] = pd.to_numeric(data[col], errors='coerce').fillna(0)
    data[col].replace([np.inf, -np.inf], 0, inplace=True)

# --- Data Smoothing ---
print("🔍 Smoothing noisy sensor data...")
window_size = 20  # A good balance of smoothing
data['SOC'] = data['SOC'].rolling(window=window_size, min_periods=1, center=True).mean()
data['Temp'] = data['Temp'].rolling(window=window_size, min_periods=1, center=True).mean()
data['SOH'] = np.clip(data['SOH'], 0, 100) # Clip SOH to a realistic 0-100 range first
data['SOH'] = data['SOH'].rolling(window=window_size, min_periods=1, center=True).mean()
print("✅ Data smoothed.")

# --- Data Preparation ---
P_LD = data['P_LD'].values
PV_LD = data['P1 (PV_LD)'].values
BAT_LD = data['P4 (BAT_LD)'].values
PV_BAT = data['P3 (PV_BAT)'].values
SOC = data['SOC'].values
Temp = data['Temp'].values
SOH = data['SOH'].values

scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data[required_columns])
scaled_data_df = pd.DataFrame(scaled_data, columns=required_columns)
print("✅ Data preprocessing completed.")

# =============================================================================
# Part 2: LSTM Model Setup and Training
# =============================================================================
# --- Main Control Switch ---
# Set to True to train a new model. Set to False to load the existing one.
# =============================================================================
# Part 2: LSTM Model Setup and Training (Upgraded Version)
# =============================================================================
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import os

# --- Main Control Switch ---
# Set to True to train a new model. Set to False to load the existing one.
TRAIN_MODEL = False

features = scaled_data_df[['P_LD', 'P1 (PV_LD)', 'P4 (BAT_LD)', 'P3 (PV_BAT)']].values
targets = scaled_data_df[['SOC', 'Temp', 'SOH']].values

def create_sequences(features, targets, sequence_length):
    X, y = [], []
    for i in range(len(features) - sequence_length):
        X.append(features[i:i + sequence_length])
        y.append(targets[i + sequence_length])
    return np.array(X), np.array(y)

sequence_length = 20
X, y = create_sequences(features, targets, sequence_length)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model_path = 'lstm_model_upgraded.keras'

if TRAIN_MODEL or not os.path.exists(model_path):
    print("\n--- 🧠 TRAINING a new, more powerful model... ---")
    
    # A deeper and wider LSTM model to better learn complex patterns
    lstm_model = tf.keras.Sequential([
        tf.keras.layers.LSTM(256, input_shape=(sequence_length, X.shape[2]), return_sequences=True),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.LSTM(128, return_sequences=True),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.LSTM(64, return_sequences=False),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(3)
    ])

    early_stopping = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
    
    lstm_model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    
    history = lstm_model.fit(X_train, y_train,
                             validation_data=(X_test, y_test),
                             epochs=150, # Increased epochs for the larger model
                             batch_size=32,
                             callbacks=[early_stopping],
                             verbose=1)

    lstm_model.save(model_path)
    
    # Save training history
    history_df = pd.DataFrame(history.history)
    history_df.to_csv('training_history_upgraded.csv', index=False)
    print(f"✅ New model trained and saved to {model_path}")
    print("✅ Training history saved to training_history_upgraded.csv")

else:
    print(f"\n--- 💾 LOADING existing model from {model_path}... ---")
    lstm_model = tf.keras.models.load_model(model_path)
    print("✅ Model loaded successfully.")

# =============================================================================
# Part 3: Prediction, Evaluation, and Postprocessing
# =============================================================================
print("\n--- 📊 Generating predictions and evaluating model... ---")
predictions_normalized = lstm_model.predict(X_test)

# Rescale data back to original units
num_features = len(required_columns)
dummy_predictions = np.zeros((predictions_normalized.shape[0], num_features))
dummy_actuals = np.zeros((y_test.shape[0], num_features))

soc_idx = required_columns.index('SOC')
temp_idx = required_columns.index('Temp')
soh_idx = required_columns.index('SOH')

dummy_predictions[:, [soc_idx, temp_idx, soh_idx]] = predictions_normalized
dummy_actuals[:, [soc_idx, temp_idx, soh_idx]] = y_test

predictions_rescaled = scaler.inverse_transform(dummy_predictions)[:, [soc_idx, temp_idx, soh_idx]]
actual_values_rescaled = scaler.inverse_transform(dummy_actuals)[:, [soc_idx, temp_idx, soh_idx]]

predicted_SOC, predicted_Temp, predicted_SOH = predictions_rescaled.T
actual_SOC, actual_Temp, actual_SOH = actual_values_rescaled.T

# --- Calculate and Print Evaluation Metrics ---
print("\n--- Model Evaluation Metrics ---")
mae_soc = mean_absolute_error(actual_SOC, predicted_SOC)
rmse_soc = np.sqrt(mean_squared_error(actual_SOC, predicted_SOC))
r2_soc = r2_score(actual_SOC, predicted_SOC)
print(f"SOC Metrics         -> MAE: {mae_soc:.2f}, RMSE: {rmse_soc:.2f}, R²: {r2_soc:.2f}")

mae_temp = mean_absolute_error(actual_Temp, predicted_Temp)
rmse_temp = np.sqrt(mean_squared_error(actual_Temp, predicted_Temp))
r2_temp = r2_score(actual_Temp, predicted_Temp)
print(f"Temperature Metrics -> MAE: {mae_temp:.2f}, RMSE: {rmse_temp:.2f}, R²: {r2_temp:.2f}")

mae_soh = mean_absolute_error(actual_SOH, predicted_SOH)
rmse_soh = np.sqrt(mean_squared_error(actual_SOH, predicted_SOH))
r2_soh = r2_score(actual_SOH, predicted_SOH)
print(f"SOH Metrics         -> MAE: {mae_soh:.2f}, RMSE: {rmse_soh:.2f}, R²: {r2_soh:.2f}")

# --- Plot Prediction vs. Actual ---
plt.figure(figsize=(14, 8))
plt.suptitle("LSTM Model Prediction vs. Actual Data")
plt.subplot(3, 1, 1); plt.plot(actual_SOC, label='Actual SOC'); plt.plot(predicted_SOC, label='Predicted SOC', linestyle='--'); plt.ylabel('SOC (%)'); plt.legend(); plt.grid(True)
plt.subplot(3, 1, 2); plt.plot(actual_Temp, label='Actual Temp'); plt.plot(predicted_Temp, label='Predicted Temp', linestyle='--'); plt.ylabel('Temp (°C)'); plt.legend(); plt.grid(True)
plt.subplot(3, 1, 3); plt.plot(actual_SOH, label='Actual SOH'); plt.plot(predicted_SOH, label='Predicted SOH', linestyle='--'); plt.ylabel('SOH (%)'); plt.xlabel('Time Step'); plt.legend(); plt.grid(True)
plt.tight_layout(rect=[0, 0.03, 1, 0.95]); plt.show()


# =============================================================================
# Part 4 & 4.5: Fuzzy Logic and Genetic Algorithm
# =============================================================================
print("\n--- 🤖 Initializing Fuzzy Logic and Genetic Algorithm... ---")
# Fuzzy Logic System Setup
SoC = ctrl.Antecedent(np.arange(0, 101, 1), 'SoC')
Load = ctrl.Antecedent(np.arange(0, max(P_LD) + 10, 1), 'Load')
Temperature = ctrl.Antecedent(np.arange(0, 101, 1), 'Temperature')
SOH_fuzzy = ctrl.Antecedent(np.arange(0, 101, 1), 'SOH')
Charging_Priority = ctrl.Consequent(np.arange(0, 101, 1), 'Charging_Priority')
Grid_Priority = ctrl.Consequent(np.arange(0, 101, 1), 'Grid_Priority')
SoC.automf(names=['low', 'medium', 'high']); Load.automf(names=['low', 'medium', 'high']); Temperature.automf(names=['low', 'medium', 'high']); SOH_fuzzy.automf(names=['low', 'medium', 'high'])
Charging_Priority['low'] = fuzz.trimf(Charging_Priority.universe, [0, 25, 50]); Charging_Priority['medium'] = fuzz.trimf(Charging_Priority.universe, [25, 50, 75]); Charging_Priority['high'] = fuzz.trimf(Charging_Priority.universe, [50, 75, 100])
Grid_Priority.automf(names=['low', 'medium', 'high'])
rule1 = ctrl.Rule(SoC['low'] & (Load['high'] | SOH_fuzzy['low']), (Charging_Priority['high'], Grid_Priority['high']))
rule2 = ctrl.Rule(SoC['medium'] & Load['medium'], (Charging_Priority['medium'], Grid_Priority['medium']))
rule3 = ctrl.Rule(SoC['high'] | Temperature['high'], (Charging_Priority['low'], Grid_Priority['low']))
rule4 = ctrl.Rule(SoC['low'] & Load['low'], (Charging_Priority['medium'], Grid_Priority['low']))
rule5 = ctrl.Rule(Temperature['high'], Charging_Priority['low'])
cost_ctrl = ctrl.ControlSystem([rule1, rule2, rule3, rule4, rule5])
cost_sim = ctrl.ControlSystemSimulation(cost_ctrl)
print("✅ Fuzzy logic system defined.")

# Genetic Algorithm Optimizer
def genetic_algorithm_optimizer(load_demand, available_pv, soc, temperature, 
                                grid_price, degradation_factor, battery_capacity_kwh,
                                population_size=50, generations=50,
                                crossover_prob=0.9, mutation_prob=0.2, patience=10):
    def fitness(solution):
        pv_to_load, pv_to_battery, battery_to_load, grid_to_load = solution
        grid_cost = grid_to_load * grid_price
        throughput = pv_to_battery + battery_to_load
        temp_stress = 1 + 0.05 * max(0, temperature - 25)
        soc_stress = 1 + 0.2 * (abs(soc - 0.5) * 2)**2
        degradation_penalty = throughput * degradation_factor * temp_stress * soc_stress
        c_rate_charge = pv_to_battery / battery_capacity_kwh
        c_rate_discharge = battery_to_load / battery_capacity_kwh
        c_rate_penalty = (max(0, c_rate_charge - 1)**2 + max(0, c_rate_discharge - 1)**2) * 5
        penalty = 0
        supplied_power = pv_to_load + battery_to_load + grid_to_load
        penalty += abs(supplied_power - load_demand) * 10
        pv_used = pv_to_load + pv_to_battery
        if pv_used > available_pv + 1e-5:
            penalty += (pv_used - available_pv) * 10
        if soc < 0.2 and battery_to_load > 0: penalty += (0.2 - soc) * 100
        if soc > 0.9 and pv_to_battery > 0: penalty += (soc - 0.9) * 100
        return grid_cost + degradation_penalty + c_rate_penalty + penalty

    def sbx_crossover(p1, p2, eta=15):
        c1, c2 = p1.copy(), p2.copy()
        for i in range(len(p1)):
            if np.random.random() < 0.5:
                beta = (2 * np.random.random())**(1 / (eta + 1)) if np.random.random() < 0.5 else (1 / (2 * (1 - np.random.random())))**(1 / (eta + 1))
                c1[i] = 0.5 * ((1 + beta) * p1[i] + (1 - beta) * p2[i])
                c2[i] = 0.5 * ((1 - beta) * p1[i] + (1 + beta) * p2[i])
        return np.clip(c1, 0, None), np.clip(c2, 0, None)

    def polynomial_mutation(ind, eta=20):
        for i in range(len(ind)):
            if np.random.random() < 1.0 / len(ind):
                delta = (2 * np.random.random())**(1 / (eta + 1)) - 1 if np.random.random() < 0.5 else 1 - (2 * (1 - np.random.random()))**(1 / (eta + 1))
                ind[i] += delta * (max(ind) if max(ind)>0 else 1)
                ind[i] = np.clip(ind[i], 0, None)
        return ind

    population = []
    for _ in range(population_size):
        pv_to_load = np.random.uniform(0, min(available_pv, load_demand))
        pv_to_battery = np.random.uniform(0, available_pv - pv_to_load)
        battery_to_load = np.random.uniform(0, min(load_demand - pv_to_load, battery_capacity_kwh * soc * 0.9))
        grid_to_load = max(0, load_demand - pv_to_load - battery_to_load)
        population.append([pv_to_load, pv_to_battery, battery_to_load, grid_to_load])
    
    best_fitness = float('inf')
    epochs_no_improve = 0
    for gen in range(generations):
        fitness_scores = [fitness(sol) for sol in population]
        current_best_fitness = min(fitness_scores)
        if current_best_fitness < best_fitness:
            best_fitness = current_best_fitness; epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        if epochs_no_improve >= patience: break
        new_population = [population[np.argmin(fitness_scores)]]
        while len(new_population) < population_size:
            p_indices = np.random.choice(range(population_size), 3, replace=False)
            winner_idx = min(p_indices, key=lambda idx: fitness_scores[idx])
            new_population.append(population[winner_idx])
        for i in range(1, population_size - 1, 2):
            if np.random.random() < crossover_prob: new_population[i], new_population[i+1] = sbx_crossover(new_population[i], new_population[i+1])
        for i in range(1, population_size):
            if np.random.random() < mutation_prob: new_population[i] = polynomial_mutation(new_population[i])
        population = new_population

    best_solution = population[np.argmin([fitness(sol) for sol in population])]
    return best_solution
print("✅ Genetic Algorithm optimizer implemented.")

# =============================================================================
# Part 5: Simulation Loop
# =============================================================================
print("\n--- ⚡ Running main simulation loop... ---")
SOC_normal = [SOC_init]; SOC_fuzzy = [SOC_init]
Battery_temp_normal = [Battery_temp_init]; Battery_temp_fuzzy = [Battery_temp_init]
Grid_power_normal = []; Grid_power_fuzzy = []
Total_cost_normal = 0; Total_cost_fuzzy = 0

min_length = len(P_LD) # Run simulation for the full length of the dataset
for k in range(min_length):
    hour = k % 24
    cost_multiplier = 3 if 17 <= hour <= 21 else (0.8 if 0 <= hour <= 6 else 1)
    current_cost_per_kWh = Cost_per_kWh * cost_multiplier
    available_pv = PV_LD[k] + PV_BAT[k]
    
    # Use actual data for simulation inputs where available
    current_load = P_LD[k]
    
    # --- Normal System ---
    sol_normal = genetic_algorithm_optimizer(current_load, available_pv, SOC_normal[-1] / 100.0, Battery_temp_normal[-1], current_cost_per_kWh, degradation_factor, Battery_Capacity_kWh)
    _, pv_to_battery_normal, battery_to_load_normal, grid_to_load_normal = sol_normal
    Grid_power_normal.append(grid_to_load_normal)
    Total_cost_normal += grid_to_load_normal * current_cost_per_kWh
    soc_change_normal = (pv_to_battery_normal * Charging_efficiency - battery_to_load_normal / Discharging_efficiency) / Battery_Capacity_kWh * 100
    SOC_normal.append(np.clip(SOC_normal[-1] + soc_change_normal, 15, 90))
    power_loss_normal = (pv_to_battery_normal * (1 - Charging_efficiency)) + (battery_to_load_normal / Discharging_efficiency - battery_to_load_normal)
    temp_rise_normal = power_loss_normal * thermal_resistance
    cooling_normal = (Battery_temp_normal[-1] - Ambient_temperature) * 0.1
    temp_change_normal = temp_rise_normal - cooling_normal
    Battery_temp_normal.append(np.clip(Battery_temp_normal[-1] + temp_change_normal, Ambient_temperature, Critical_temp))

    # --- Fuzzy Logic System ---
    # Use actual data for fuzzy controller inputs for a more realistic simulation
    cost_sim.input['SoC'] = SOC[k]; cost_sim.input['SOH'] = SOH[k]; cost_sim.input['Temperature'] = Temp[k]; cost_sim.input['Load'] = current_load
    cost_sim.compute()
    charging_priority = cost_sim.output.get('Charging_Priority', 50); grid_priority = cost_sim.output.get('Grid_Priority', 50)
    fuzzy_grid_price = current_cost_per_kWh * (1 + (grid_priority - 50) / 100)
    fuzzy_degradation_factor = degradation_factor * (1 + (50 - charging_priority) / 50)
    sol_fuzzy = genetic_algorithm_optimizer(current_load, available_pv, SOC_fuzzy[-1] / 100.0, Battery_temp_fuzzy[-1], fuzzy_grid_price, fuzzy_degradation_factor, Battery_Capacity_kWh)
    _, pv_to_battery_fuzzy, battery_to_load_fuzzy, grid_to_load_fuzzy = sol_fuzzy
    Grid_power_fuzzy.append(grid_to_load_fuzzy)
    Total_cost_fuzzy += grid_to_load_fuzzy * current_cost_per_kWh
    soc_change_fuzzy = (pv_to_battery_fuzzy * Charging_efficiency - battery_to_load_fuzzy / Discharging_efficiency) / Battery_Capacity_kWh * 100
    SOC_fuzzy.append(np.clip(SOC_fuzzy[-1] + soc_change_fuzzy, 15, 90))
    power_loss_fuzzy = (pv_to_battery_fuzzy * (1 - Charging_efficiency)) + (battery_to_load_fuzzy / Discharging_efficiency - battery_to_load_fuzzy)
    temp_rise_fuzzy = power_loss_fuzzy * thermal_resistance
    cooling_fuzzy = (Battery_temp_fuzzy[-1] - Ambient_temperature) * 0.1
    temp_change_fuzzy = temp_rise_fuzzy - cooling_fuzzy
    Battery_temp_fuzzy.append(np.clip(Battery_temp_fuzzy[-1] + temp_change_fuzzy, Ambient_temperature, Critical_temp))

print("✅ Simulation Loop Completed.")

# =============================================================================
# Part 6 & 7: Simulation Results and SOH Analysis
# =============================================================================
print("\n--- 📜 Generating final results and plots... ---")
# SOH Calculation
SOH_calc_normal = [SOH_init]; SOH_calc_fuzzy = [SOH_init]; alpha = 0.002; beta = 0.001
for k in range(1, len(SOC_normal)):
    DoD_t_normal = abs(SOC_normal[k] - SOC_normal[k-1])
    DoD_t_fuzzy = abs(SOC_fuzzy[k] - SOC_fuzzy[k-1])
    temp_stress_normal = (max(0, Battery_temp_normal[k] - 25))**1.5 
    temp_stress_fuzzy = (max(0, Battery_temp_fuzzy[k] - 25))**1.5
    SOH_calc_normal.append(max(0, SOH_calc_normal[-1] - alpha * DoD_t_normal - beta * temp_stress_normal))
    SOH_calc_fuzzy.append(max(0, SOH_calc_fuzzy[-1] - alpha * DoD_t_fuzzy - beta * temp_stress_fuzzy))

# --- Plotting ---
plt.figure(figsize=(12, 8))
plt.plot(SOH_calc_normal, label='Normal System SOH')
plt.plot(SOH_calc_fuzzy, label='Fuzzy Logic System SOH', linestyle='--')
plt.title('SOH Comparison Over Time'); plt.xlabel('Time Step'); plt.ylabel('SOH (%)'); plt.legend(); plt.grid(True); plt.show()

plt.figure(figsize=(12, 8))
plt.plot(Grid_power_normal, label='Normal System Grid Power')
plt.plot(Grid_power_fuzzy, label='Fuzzy Logic System Grid Power', linestyle='--')
plt.title('Grid Power Usage Comparison'); plt.xlabel('Time Step'); plt.ylabel('Power (kW)'); plt.legend(); plt.grid(True); plt.show()

plt.figure(figsize=(12, 8))
plt.plot(SOC_normal, label='Normal System SOC')
plt.plot(SOC_fuzzy, label='Fuzzy Logic System SOC', linestyle='--')
plt.title('SOC Comparison Over Time'); plt.xlabel('Time Step'); plt.ylabel('SOC (%)'); plt.legend(); plt.grid(True); plt.show()

# =============================================================================
# Part 8 & 9: Final Summary
# =============================================================================
print("\n=== Final Summary and Recommendations ===")
print(f"Total Cost (Normal System): ${Total_cost_normal:.2f}")
print(f"Total Cost (Fuzzy Logic System): ${Total_cost_fuzzy:.2f}")
print(f"Cost Savings Using Fuzzy Logic: ${Total_cost_normal - Total_cost_fuzzy:.2f} ({((Total_cost_normal - Total_cost_fuzzy) / Total_cost_normal) * 100:.2f}%)")
print("-" * 30)
print(f"Final SOH (Normal System): {SOH_calc_normal[-1]:.2f} %")
print(f"Final SOH (Fuzzy Logic System): {SOH_calc_fuzzy[-1]:.2f} %")
print(f"SOH Improvement Using Fuzzy Logic: {SOH_calc_fuzzy[-1] - SOH_calc_normal[-1]:.2f} %")

summary_data = {
    'Metric': ['Total Cost ($)', 'Final SOH (%)'],
    'Normal System': [Total_cost_normal, SOH_calc_normal[-1]],
    'Fuzzy Logic System': [Total_cost_fuzzy, SOH_calc_fuzzy[-1]]
}
summary_df = pd.DataFrame(summary_data)
summary_df.to_csv("final_summary_statistics.csv", index=False)
print("\n✅ Summary statistics saved to final_summary_statistics.csv.")

systems = ['Normal System', 'Fuzzy Logic System']
total_costs = [Total_cost_normal, Total_cost_fuzzy]
final_sohs = [SOH_calc_normal[-1], SOH_calc_fuzzy[-1]]

fig, ax1 = plt.subplots(figsize=(8, 6))
ax1.bar(systems, total_costs, color=['skyblue', 'lightgreen'], label='Total Cost')
ax1.set_ylabel('Total Cost ($)', color='blue')
ax1.tick_params(axis='y', labelcolor='blue')

ax2 = ax1.twinx()
ax2.plot(systems, final_sohs, color='red', marker='o', linestyle='--', linewidth=2, label='Final SOH')
ax2.set_ylabel('Final SOH (%)', color='red')
ax2.tick_params(axis='y', labelcolor='red')
ax2.set_ylim(min(final_sohs) - 0.1, 100)

plt.title('Total Cost vs. Final SOH Comparison')
fig.tight_layout()
plt.show()