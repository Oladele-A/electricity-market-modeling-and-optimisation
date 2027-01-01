import numpy as np
import pandas as pd
from IPython.display import display

import pyomo.environ as pyo
from pyomo.environ import SolverFactory
from pyomo.environ import Suffix
from pyomo.opt import TerminationCondition

from Scripts.data_loader import load_data

# Load data
data = load_data()

# Assign DataFrames
conventional_generators = data['conventional_generators']
cost_conventional_generators = data['cost_conventional_generators']
wind_farms = data['wind_farms']
wind_farms_availability = data['wind_farm_availability']
system_demand = data['system_demand']
demand_data = data['system_load_data'].copy()
network_data = data['network_data']

def show_data():
    for name, df in data.items():
        print(f'DataFrame:{name}')
        display(df.head())

# Create data for demand bid price
def set_demand_bid_price():
    rng = np.random.default_rng(42)
    bid_price = rng.integers(25,50, (len(demand_data),))

    demand_data['bid_price[$/MWh]'] = bid_price

    # display(demand_data)

# Function to get user input specifying the hour for market clearing
def get_hour():
    while True:
        try:
            hour = int(input('Select an hour for market clearing (1-24):'))

            if 1 <= hour <= 24:
                break

            print('Please enter an hour between 1 and 24.')\

        except ValueError:
            print('Invalid input. Please enter an integer between 1 and 24.')

    print(f'Running copper plate model for hour {hour}')
    return hour

# Function to create sets for system components (plants, wind farms, demands)
def create_set(using_index):
    return pyo.Set(initialize=using_index, ordered=True)

# Function to create non-negative real variables 
def create_real_variable(index_set:pyo.Set):
    return pyo.Var(index_set, domain=pyo.NonNegativeReals)

set_demand_bid_price()

# MARK: Model Formulation
def build_model(hour:int):

    demand = system_demand.loc[hour].item()

    model = pyo.ConcreteModel()

    # Create sets for system components
    model.plants = create_set(using_index=conventional_generators.index)
    model.wind_farms = create_set(using_index=wind_farms.index)
    model.loads = create_set(using_index=demand_data.index)

    # Create parameters for system input
    model.bid_price = pyo.Param(model.loads, initialize=demand_data['bid_price[$/MWh]'])
    model.system_load_share = pyo.Param(model.loads, initialize= demand_data['system_load_share[%]'])

    model.plant_day_ahead_offer_price = pyo.Param(model.plants, initialize=cost_conventional_generators['plant_day_ahead_offer_price[$/MWh]'])
    model.plant_max_power = pyo.Param(model.plants, initialize=conventional_generators['plant_max_power[MW]'])

    model.wind_production_cost = pyo.Param(model.wind_farms, initialize=wind_farms['wind_production_cost[$/MWh]'])
    model.wind_capacity = pyo.Param(model.wind_farms, initialize=wind_farms['wind_capacity[MW]'])
    model.wind_availability = pyo.Param(model.wind_farms, initialize=wind_farms_availability.loc[hour])

    # Create decision variables
    model.plant_production = create_real_variable(model.plants)
    model.wind_production = create_real_variable(model.wind_farms)
    model.load_consumption = create_real_variable(model.loads)

    # Define the objective function
    def objective_rule(model):
        demand_utility = pyo.sum_product(model.bid_price, model.load_consumption)
        plant_power_cost = pyo.sum_product(model.plant_day_ahead_offer_price, model.plant_production)
        wind_power_cost = pyo.sum_product(model.wind_production_cost, model.wind_production)
    
        return demand_utility - plant_power_cost - wind_power_cost

    model.social_welfare = pyo.Objective(rule=objective_rule, sense=pyo.maximize)


    # Define the constraints rule. The non-negativity of the variables already enforces the lower limit to zero 
    def consumption_rule(model, i):
        return model.load_consumption[i] <= demand * model.system_load_share[i]/100

    def wind_production_rule(model, i):
        return model.wind_production[i] <= model.wind_capacity[i] * model.wind_availability[i]

    def plant_production_rule(model,i):
        return model.plant_production[i] <= model.plant_max_power[i]

    def power_balance_rule(model):
        demand = sum(model.load_consumption[i] for i in model.loads)
        plant_production = pyo.summation(model.plant_production)
        wind_production = pyo.summation(model.wind_production)

        return (demand-plant_production-wind_production) == 0

    # Add the constraints to the model
    model.load_constraint = pyo.Constraint(model.loads, rule=consumption_rule)
    model.wind_production_constraint = pyo.Constraint(model.wind_farms, rule=wind_production_rule)
    model.plant_max_production_constraint = pyo.Constraint(model.plants, rule=plant_production_rule)
    model.power_balance_constraint = pyo.Constraint(rule=power_balance_rule)

    # Define the dual
    model.dual = pyo.Suffix(direction=Suffix.IMPORT)

    return model

# MARK: Solver and Dual

def solve_model(model, solver_name="cplex_direct", verbose=True):
    solver = SolverFactory(solver_name)
    results = solver.solve(model)

    if results.solver.termination_condition == TerminationCondition.optimal:
        if verbose:
            print("Optimal solution found")
    else:
        print(f"Termination condition: {results.solver.termination_condition}")

    return results

def get_dual(model):
    dual_price = model.dual[model.power_balance_constraint]

    return dual_price

# MARK: Evaluation Helper Functions  

def get_plant_result(model):
    return model.plant_production.get_values()

def get_wind_result(model):
    return model.wind_production.get_values()

def get_load_result(model):
    return model.load_consumption.get_values()

# MARK: Result Evaluation

def get_social_welfare(model, verbose=True):
    if verbose:
        display(f"Social Welfare is $: {model.social_welfare():.2f}")

    return model.social_welfare()

def extract_single_hour_wind_result(model):
    wind_supply = pd.DataFrame({
        "wind_dispatch": get_wind_result(model),
        "offer_price": model.wind_production_cost.extract_values(),
        "wind_capacity": model.wind_capacity.extract_values(),
        "wind_availability": model.wind_availability.extract_values()
    })

    wind_supply['wind_available_output'] = wind_supply['wind_capacity'] * wind_supply['wind_availability']

    return wind_supply

def extract_single_hour_plant_results(model):
    plant_supply = pd.DataFrame({
        "plant_dispatch": get_plant_result(model),
        "offer_price": model.plant_day_ahead_offer_price.extract_values()
    })

    return plant_supply

def extract_single_hour_load_results(model):
    cleared_demand = pd.DataFrame({
        "cleared_demand": get_load_result(model)
    })

    return cleared_demand

def extract_all_hour_summary():
    plant_results = {}
    wind_results = {}
    load_results = {}
    clearing_price = {}
    social_welfare = {}

    for hour in range(1,24):
        model = build_model(hour)
        solve_model(model, verbose=False)

        clearing_price[hour] = get_dual(model)
        social_welfare[hour] = get_social_welfare(model, verbose=False)
        plant_results[hour] = get_plant_result(model)
        wind_results[hour] = get_wind_result(model)
        load_results[hour] = get_load_result(model)

    plant_df = pd.DataFrame(plant_results).transpose().rename_axis('Hour')
    wind_df = pd.DataFrame(wind_results).transpose().rename_axis('Hour')
    load_df = pd.DataFrame(load_results).transpose().rename_axis('Hour')

    market_df = pd.DataFrame({
        "Clearing price[$/MWh]": clearing_price,
        "Social welfare[$]": social_welfare
    }).rename_axis('Hour')

    return plant_df, wind_df, load_df, market_df

