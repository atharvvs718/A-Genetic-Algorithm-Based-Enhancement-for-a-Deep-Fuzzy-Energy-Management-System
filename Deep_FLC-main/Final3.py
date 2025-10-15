
# -*- coding: utf-8 -*-
"""
Part 1: Data Loading, Initialization, and Preprocessing


"""
# Import necessary libraries
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

# File path to the dataset
file_path = r"C:\Users\avshi\OneDrive\Desktop\Deep_FLC-main(1st)\Deep_FLC-main\EMSmerged.csv" 

# Load the dataset
try:
    data = pd.read_csv(file_path)
    print("Dataset successfully loaded.")
except FileNotFoundError:
    raise FileNotFoundError(f"File not found at: {file_path}")

# Parameters for the battery system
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
degradation_factor = 0.005 # Base degradation factor for GA
thermal_resistance = 0.5 # Degrees C per kW of power loss

# Clean column names
data.columns = [col.strip().replace('\ufeff', '') for col in data.columns]

# Define and check for required columns
required_columns = ['P_LD', 'P1 (PV_LD)', 'P4 (BAT_LD)', 'P3 (PV_BAT)', 'SOC', 'SOH', 'Temp']
missing_cols = [col for col in required_columns if col not in data.columns]
if missing_cols:
    raise ValueError(f"Missing columns in CSV: {missing_cols}")

# Convert to numeric & handle missing/infinite values
for col in required_columns:
    data[col] = pd.to_numeric(data[col], errors='coerce').fillna(0)
    data[col].replace([np.inf, -np.inf], 0, inplace=True)


print("🔍 Smoothing noisy sensor data...")
window_size = 30

data['SOC'] = data['SOC'].rolling(window=window_size, min_periods=1, center=True).mean()
data['Temp'] = data['Temp'].rolling(window=window_size, min_periods=1, center=True).mean()
data['SOH'] = np.clip(data['SOH'], 0, 100)
data['SOH'] = data['SOH'].rolling(window=window_size, min_periods=1, center=True).mean()
print("✅ Data smoothed.")

# WARNING: The SOH data looks fundamentally incorrect due to its scale (spikes > 2000).
# Smoothing it will not fix the underlying issue.
# You MUST investigate where this data comes from.
# As a temporary measure to make it usable, you could try to normalize it,
# but the results may not be meaningful.
# For example, you could cap it at 100 if you assume anything above is an error.
data['SOH'] = np.clip(data['SOH'], 0, 100)
data['SOH'] = data['SOH'].rolling(window=window_size, min_periods=1, center=True).mean()

print("✅ Data smoothed.")


# The rest of your script follows...
# Extract values for simulation
P_LD = data['P_LD'].values
# ...etc    

# Extract values for simulation
P_LD = data['P_LD'].values
PV_LD = data['P1 (PV_LD)'].values
BAT_LD = data['P4 (BAT_LD)'].values
PV_BAT = data['P3 (PV_BAT)'].values
SOC = data['SOC'].values
Temp = data['Temp'].values
SOH = data['SOH'].values

# Normalize data
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data[required_columns])
scaled_data_df = pd.DataFrame(scaled_data, columns=required_columns)
scaled_data_df.to_csv('preprocessed_data.csv', index=False)
print("✅ Data preprocessing completed.")

# -*- coding: utf-8 -*-
"""
Part 2: LSTM Model Setup and Training
"""
# MODIFIED: This entire section is upgraded for better prediction performance.
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping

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

# A more powerful, regularized LSTM model architecture
lstm_model = tf.keras.Sequential([
    tf.keras.layers.LSTM(128, input_shape=(sequence_length, X.shape[2]), return_sequences=True),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.LSTM(64, return_sequences=False),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(3) # Output layer for SOC, Temp, SOH
])

# Add EarlyStopping to prevent overfitting and find the best model automatically
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

lstm_model.compile(optimizer='adam', loss='mse', metrics=['mae'])

# Train for more epochs, letting EarlyStopping find the optimal point
history = lstm_model.fit(X_train, y_train,
                         validation_data=(X_test, y_test),
                         epochs=100,  # Increased epochs
                         batch_size=32,
                         callbacks=[early_stopping], # Use the callback
                         verbose=1)

lstm_model.save('lstm_model.keras')
print("✅ LSTM model training completed.")


# -*- coding: utf-8 -*-
"""
Part 2: LSTM Model Setup and Training (DUPLICATE AS PER ORIGINAL)
"""
print("\n--- NOTE: Second 'Part 2' block is a structural duplicate as per the original script. ---\n")
# This section intentionally left as a duplicate to match the original file structure.

# -*- coding: utf-8 -*-
"""
Part 3: Prediction and Postprocessing
"""
from sklearn.metrics import mean_squared_error, mean_absolute_error

lstm_model = tf.keras.models.load_model('lstm_model.keras')
predictions_normalized = lstm_model.predict(X_test)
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

plt.figure(figsize=(14, 8)); plt.suptitle("LSTM Model Prediction vs. Actual Data")
plt.subplot(3, 1, 1); plt.plot(actual_SOC, label='Actual SOC'); plt.plot(predicted_SOC, label='Predicted SOC', linestyle='--'); plt.title('SOC'); plt.legend(); plt.grid(True)
plt.subplot(3, 1, 2); plt.plot(actual_Temp, label='Actual Temp'); plt.plot(predicted_Temp, label='Predicted Temp', linestyle='--'); plt.title('Temperature'); plt.legend(); plt.grid(True)
plt.subplot(3, 1, 3); plt.plot(actual_SOH, label='Actual SOH'); plt.plot(predicted_SOH, label='Predicted SOH', linestyle='--'); plt.title('SOH'); plt.legend(); plt.grid(True)
plt.tight_layout(rect=[0, 0.03, 1, 0.95]); plt.show()

# -*- coding: utf-8 -*-
"""
Part 4: Fuzzy Logic System Setup and Rules
"""
import skfuzzy as fuzz
from skfuzzy import control as ctrl

SoC = ctrl.Antecedent(np.arange(0, 101, 1), 'SoC')
Load = ctrl.Antecedent(np.arange(0, max(P_LD) + 10, 1), 'Load')
Temperature = ctrl.Antecedent(np.arange(0, 101, 1), 'Temperature')
SOH = ctrl.Antecedent(np.arange(0, 101, 1), 'SOH')
Charging_Priority = ctrl.Consequent(np.arange(0, 101, 1), 'Charging_Priority')
Grid_Priority = ctrl.Consequent(np.arange(0, 101, 1), 'Grid_Priority')
SoC.automf(names=['low', 'medium', 'high']); Load.automf(names=['low', 'medium', 'high']); Temperature.automf(names=['low', 'medium', 'high']); SOH.automf(names=['low', 'medium', 'high'])
Charging_Priority['low'] = fuzz.trimf(Charging_Priority.universe, [0, 25, 50]); Charging_Priority['medium'] = fuzz.trimf(Charging_Priority.universe, [25, 50, 75]); Charging_Priority['high'] = fuzz.trimf(Charging_Priority.universe, [50, 75, 100])
Grid_Priority.automf(names=['low', 'medium', 'high'])
rule1 = ctrl.Rule(SoC['low'] & (Load['high'] | SOH['low']), (Charging_Priority['high'], Grid_Priority['high']))
rule2 = ctrl.Rule(SoC['medium'] & Load['medium'], (Charging_Priority['medium'], Grid_Priority['medium']))
rule3 = ctrl.Rule(SoC['high'] | Temperature['high'], (Charging_Priority['low'], Grid_Priority['low']))
rule4 = ctrl.Rule(SoC['low'] & Load['low'], (Charging_Priority['medium'], Grid_Priority['low']))
rule5 = ctrl.Rule(Temperature['high'], Charging_Priority['low'])
cost_ctrl = ctrl.ControlSystem([rule1, rule2, rule3, rule4, rule5])
cost_sim = ctrl.ControlSystemSimulation(cost_ctrl)
print("✅ Fuzzy logic system defined.")

# -*- coding: utf-8 -*-
"""
Part 4.5: Genetic Algorithm Optimizer Implementation
"""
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
            best_fitness = current_best_fitness
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        if epochs_no_improve >= patience:
            break
        new_population = [population[np.argmin(fitness_scores)]]
        while len(new_population) < population_size:
            p_indices = np.random.choice(range(population_size), 3, replace=False)
            winner_idx = min(p_indices, key=lambda idx: fitness_scores[idx])
            new_population.append(population[winner_idx])
        for i in range(1, population_size - 1, 2):
            if np.random.random() < crossover_prob:
                new_population[i], new_population[i+1] = sbx_crossover(new_population[i], new_population[i+1])
        for i in range(1, population_size):
            if np.random.random() < mutation_prob:
                new_population[i] = polynomial_mutation(new_population[i])
        population = new_population

    best_solution = population[np.argmin([fitness(sol) for sol in population])]
    return best_solution
print("✅ Upgraded Genetic Algorithm optimizer implemented.")

# -*- coding: utf-8 -*-
"""
Part 5: Simulation Loop for Fuzzy and Normal Systems
"""
SOC_normal = [SOC_init]; SOC_fuzzy = [SOC_init]
Battery_temp_normal = [Battery_temp_init]; Battery_temp_fuzzy = [Battery_temp_init]
Grid_power_normal = []; Grid_power_fuzzy = []
Charging_Priority_dynamic = []
Total_cost_normal = 0; Total_cost_fuzzy = 0

min_length = min(len(P_LD), len(predicted_SOC))
for k in range(min_length):
    hour = k % 24
    cost_multiplier = 3 if 17 <= hour <= 21 else (0.8 if 0 <= hour <= 6 else 1)
    current_cost_per_kWh = Cost_per_kWh * cost_multiplier
    available_pv = PV_LD[k] + PV_BAT[k]
    
    # --- Normal System ---
    sol_normal = genetic_algorithm_optimizer(P_LD[k], available_pv, SOC_normal[-1] / 100.0, Battery_temp_normal[-1], current_cost_per_kWh, degradation_factor, Battery_Capacity_kWh)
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
    cost_sim.input['SoC'] = predicted_SOC[k]; cost_sim.input['SOH'] = predicted_SOH[k]; cost_sim.input['Temperature'] = predicted_Temp[k]; cost_sim.input['Load'] = P_LD[k]
    cost_sim.compute()
    charging_priority = cost_sim.output.get('Charging_Priority', 50); grid_priority = cost_sim.output.get('Grid_Priority', 50)
    fuzzy_grid_price = current_cost_per_kWh * (1 + (grid_priority - 50) / 100)
    fuzzy_degradation_factor = degradation_factor * (1 + (50 - charging_priority) / 50)
    sol_fuzzy = genetic_algorithm_optimizer(P_LD[k], available_pv, SOC_fuzzy[-1] / 100.0, Battery_temp_fuzzy[-1], fuzzy_grid_price, fuzzy_degradation_factor, Battery_Capacity_kWh)
    _, pv_to_battery_fuzzy, battery_to_load_fuzzy, grid_to_load_fuzzy = sol_fuzzy
    Grid_power_fuzzy.append(grid_to_load_fuzzy)
    Total_cost_fuzzy += grid_to_load_fuzzy * current_cost_per_kWh
    soc_change_fuzzy = (pv_to_battery_fuzzy * Charging_efficiency - battery_to_load_fuzzy / Discharging_efficiency) / Battery_Capacity_kWh * 100
    SOC_fuzzy.append(np.clip(SOC_fuzzy[-1] + soc_change_fuzzy, 15, 90))
    power_loss_fuzzy = (pv_to_battery_fuzzy * (1 - Charging_efficiency)) + (battery_to_load_fuzzy / Discharging_efficiency - battery_to_load_fuzzy)
    temp_rise_fuzzy = power_loss_fuzzy * thermal_resistance
    cooling_fuzzy = (Battery_temp_fuzzy[-1] - Ambient_temperature) * 0.1
    temp_change_fuzzy = temp_rise_fuzzy - cooling_fuzzy - 0.05 * (charging_priority / 100)
    Battery_temp_fuzzy.append(np.clip(Battery_temp_fuzzy[-1] + temp_change_fuzzy, Ambient_temperature, Critical_temp))
    Charging_Priority_dynamic.append(charging_priority)
print("✅ Simulation Loop Completed.")

# -*- coding: utf-8 -*-
"""
Part 6: Visualization of Simulation Results
"""
plt.figure(figsize=(10, 6)); plt.plot(SOC_normal, label='Normal System SOC'); plt.plot(SOC_fuzzy, label='Fuzzy Logic System SOC'); plt.title('SOC Comparison'); plt.legend(); plt.grid(True); plt.show()
plt.figure(figsize=(10, 6)); plt.plot(Battery_temp_normal, label='Normal System Temperature'); plt.plot(Battery_temp_fuzzy, label='Fuzzy Logic System Temperature'); plt.title('Battery Temperature Comparison'); plt.legend(); plt.grid(True); plt.show()
plt.figure(figsize=(10, 6)); plt.plot(Grid_power_normal, label='Normal System Grid Power'); plt.plot(Grid_power_fuzzy, label='Fuzzy Logic System Grid Power'); plt.title('Grid Power Comparison'); plt.legend(); plt.grid(True); plt.show()
DoD_normal = [abs(SOC_normal[i] - SOC_normal[i + 1]) for i in range(len(SOC_normal) - 1)]
DoD_fuzzy = [abs(SOC_fuzzy[i] - SOC_fuzzy[i + 1]) for i in range(len(SOC_fuzzy) - 1)]
plt.figure(figsize=(10, 6)); plt.plot(DoD_normal, label='DoD Normal System'); plt.plot(DoD_fuzzy, label='DoD Fuzzy Logic System'); plt.title('DoD Comparison'); plt.legend(); plt.grid(True); plt.show()
plt.figure(figsize=(10, 6)); plt.plot(Charging_Priority_dynamic, label='Charging Priority'); plt.title('Dynamic Charging Priority'); plt.legend(); plt.grid(True); plt.show()
total_costs = [Total_cost_normal, Total_cost_fuzzy]; systems = ['Normal System', 'Fuzzy Logic System']
plt.figure(figsize=(8, 6)); plt.bar(systems, total_costs, color=['blue', 'green']); plt.ylabel('Total Cost ($)'); plt.title('Total Cost Comparison'); plt.tight_layout(); plt.show()

# -*- coding: utf-8 -*-
"""
Part 7: Battery Health Analysis and SOH Metrics
"""
SOH_normal = [SOH_init]; SOH_fuzzy = [SOH_init]; alpha = 0.002; beta = 0.001
for k in range(1, len(SOC_normal)):
    DoD_t_normal = abs(SOC_normal[k] - SOC_normal[k-1])
    DoD_t_fuzzy = abs(SOC_fuzzy[k] - SOC_fuzzy[k-1])
    temp_stress_normal = (max(0, Battery_temp_normal[k] - 25))**1.5
    temp_stress_fuzzy = (max(0, Battery_temp_fuzzy[k] - 25))**1.5
    SOH_normal.append(max(0, SOH_normal[-1] - alpha * DoD_t_normal - beta * temp_stress_normal))
    SOH_fuzzy.append(max(0, SOH_fuzzy[-1] - alpha * DoD_t_fuzzy - beta * temp_stress_fuzzy))
avg_dod_normal = np.mean(DoD_normal); avg_dod_fuzzy = np.mean(DoD_fuzzy)
print(f"Final SOH - Normal: {SOH_normal[-1]:.2f}% | Fuzzy: {SOH_fuzzy[-1]:.2f}%")
plt.figure(figsize=(10, 6)); plt.plot(SOH_normal, label='Normal System SOH'); plt.plot(SOH_fuzzy, label='Fuzzy Logic System SOH'); plt.title('SOH Comparison'); plt.legend(); plt.grid(True); plt.show()
plt.figure(figsize=(10, 6)); plt.plot(DoD_normal, label='DoD Normal System'); plt.plot(DoD_fuzzy, label='DoD Fuzzy Logic System'); plt.title('DoD Comparison'); plt.legend(); plt.grid(True); plt.show()
plt.figure(figsize=(8, 6)); systems = ['Normal System', 'Fuzzy Logic System']; avg_dod_values = [avg_dod_normal, avg_dod_fuzzy]; plt.bar(systems, avg_dod_values, color=['blue', 'green']); plt.title('Average DoD Comparison'); plt.tight_layout(); plt.show()

# -*- coding: utf-8 -*-
"""
Part 8: Advanced Visualization and Summary Statistics
"""
plt.figure(figsize=(14, 8)); plt.subplot(2, 1, 1); plt.plot(SOC_normal, label='SOC Normal'); plt.plot(SOC_fuzzy, label='SOC Fuzzy'); plt.title('SOC Comparison'); plt.legend(); plt.grid(True); plt.subplot(2, 1, 2); plt.plot(SOH_normal, label='SOH Normal'); plt.plot(SOH_fuzzy, label='SOH Fuzzy'); plt.title('SOH Comparison'); plt.legend(); plt.grid(True); plt.tight_layout(); plt.show()
plt.figure(figsize=(14, 8)); plt.subplot(2, 1, 1); plt.plot(Grid_power_normal, label='Grid Power Normal'); plt.plot(Grid_power_fuzzy, label='Grid Power Fuzzy'); plt.title('Grid Power Comparison'); plt.legend(); plt.grid(True); plt.subplot(2, 1, 2); plt.plot(BAT_LD, label='Battery Power Original', linestyle='--'); plt.title('Battery Power Comparison'); plt.legend(); plt.grid(True); plt.tight_layout(); plt.show()
total_energy_normal = np.sum(Grid_power_normal); total_energy_fuzzy = np.sum(Grid_power_fuzzy)
avg_temp_normal = np.mean(Battery_temp_normal); avg_temp_fuzzy = np.mean(Battery_temp_fuzzy)
efficiency_normal = np.sum(BAT_LD) / (total_energy_normal + np.sum(BAT_LD)); efficiency_fuzzy = np.sum(BAT_LD) / (total_energy_fuzzy + np.sum(BAT_LD))
plt.figure(figsize=(8, 6)); efficiency_values = [efficiency_normal, efficiency_fuzzy]; systems = ['Normal System', 'Fuzzy Logic System']; plt.bar(systems, efficiency_values, color=['blue', 'green']); plt.ylabel('Energy Efficiency'); plt.title('Energy Efficiency Comparison'); plt.tight_layout(); plt.show()

# -*- coding: utf-8 -*-
"""
Part 9 & 10: Insights, Final Summary, and Recommendations
"""
print("\n=== Final Summary and Recommendations ===")
print(f"Total Cost (Normal System): ${Total_cost_normal:.2f}")
print(f"Total Cost (Fuzzy Logic System): ${Total_cost_fuzzy:.2f}")
print(f"Cost Savings Using Fuzzy Logic: ${Total_cost_normal - Total_cost_fuzzy:.2f}")
print(f"Final SOH (Normal System): {SOH_normal[-1]:.2f} %")
print(f"Final SOH (Fuzzy Logic System): {SOH_fuzzy[-1]:.2f} %")
print(f"SOH Improvement Using Fuzzy Logic: {SOH_fuzzy[-1] - SOH_normal[-1]:.2f} %")
summary_data = {'Metric': ['Total Cost (Normal)', 'Total Cost (Fuzzy)', 'Final SOH (Normal)', 'Final SOH (Fuzzy)'], 'Value': [Total_cost_normal, Total_cost_fuzzy, SOH_normal[-1], SOH_fuzzy[-1]]}
summary_df = pd.DataFrame(summary_data)
summary_df.to_csv("final_summary_statistics.csv", index=False)
print("Summary statistics saved to final_summary_statistics.csv.")