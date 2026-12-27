import numpy as np
import pandas as pd
from IPython.display import display

import pyomo.environ as pyo
from pyomo.environ import SolverFactory
from pyomo.opt import TerminationCondition

from Scripts.data_loader import load_data

# Load data
data = load_data()

def show_data():
    for name, df in data.items():
        print(f'DataFrame:{name}')
        display(df.head())

# Assign DataFrames
conventional_generators = data['conventional_generators']
cost_conventional_generators = data['cost_conventional_generators']
wind_farms = data['wind_farms']
wind_farms_availability = data['wind_farm_availability']
system_demand = data['system_demand']
demand_data = data['system_load_data'].copy()
network_data = data['network_data']

# Create data for demand bid price
def set_demand_bid_price():
    rng = np.random.default_rng(42)
    bid_price = rng.integers(100,300, (len(demand_data),))

    demand_data['bid_price[$/MWh]'] = bid_price
    display(demand_data.head())

# Single hour copper plate market clearing 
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

def create_set(using_index):
    return pyo.Set(initialize=using_index, ordered=True)

def create_parameter(model:pyo.ConcreteModel, index_set:pyo.Set, df:pd.DataFrame):
    for i in df.columns:
        param_name = i.split('[')[0].strip()
        setattr(model, 
                param_name, 
                pyo.Param(index_set, initialize=df[i])
                )

def create_real_variable(index_set:pyo.Set):
    return pyo.Var(index_set, domain=pyo.NonNegativeReals)

def create_binary_variable(index_set:pyo.Set):
    return pyo.Var(index_set, domain=pyo.Binary)

def build_model():
    set_demand_bid_price()
    hour = get_hour()
    demand = system_demand.loc[hour].item()

    model = pyo.ConcreteModel()

    # Create Sets
    model.plants = create_set(using_index=conventional_generators.index)
    model.wind_farms = create_set(using_index=wind_farms.index)
    model.loads = create_set(using_index=demand_data.index)

    # Create Parameters 
    create_parameter(model=model, index_set=model.plants, df=conventional_generators)
    create_parameter(model=model, index_set=model.plants, df=cost_conventional_generators)

    create_parameter(model=model, index_set=model.wind_farms, df=wind_farms)
    model.wind_availability = pyo.Param(model.wind_farms, initialize=wind_farms_availability.loc[hour])

    create_parameter(model=model, index_set=model.loads, df=demand_data)

    # Create decision variables
    model.plant_production = create_real_variable(model.plants)
    model.wind_production = create_real_variable(model.wind_farms)
    model.load_consumption = create_real_variable(model.loads)

    model.plant_commitment = create_binary_variable(model.plants)
    model.plant_startup = create_binary_variable(model.plants)

    # Define the objective function

    def objective_rule(model):
    
        demand_utility = pyo.sum_product(model.bid_price, model.load_consumption)

        plant_power_cost = pyo.sum_product(model.plant_day_ahead_offer_price, model.plant_production)

        plant_startup_cost = pyo.sum_product(model.plant_startup_cost, model.plant_startup)

        wind_power_cost = pyo.sum_product(model.wind_production_cost, model.wind_production)
    

        return demand_utility - plant_power_cost - plant_startup_cost - wind_power_cost

    model.social_welfare = pyo.Objective(rule=objective_rule, sense=pyo.maximize)


    # Define the constraints rule
    def consumption_rule(model, i):
        return model.load_consumption[i] <= demand * model.system_load_share[i]/100

    def wind_production_rule(model, i):
        return model.wind_production[i] <= model.wind_capacity[i] * model.wind_availability[i]

    def plant_upper_limit_rule(model,i):
        return model.plant_production[i] <= model.plant_max_power[i] * model.plant_commitment[i]

    def plant_lower_limit_rule(model,i):
        return model.plant_production[i] >= model.plant_min_power[i] * model.plant_commitment[i]

    def plant_startup_transition_rule(model,i):
        # Force startup variable to 1 whenever a plant transitions from offline to online
        return model.plant_startup[i] >= model.plant_commitment[i] - model.plant_initial_status[i]

    def plant_startup_initial_status_rule(model,i):
        # Ensure that a plant that was initially online cannot incur a startup cost
        return model.plant_startup[i] <= 1 - model.plant_initial_status[i]

    def plant_startup_commitment_rule(model,i):
        # Ensure that a plant cannot have a startup event if it is not committed during the hour
        return model.plant_startup[i] <= model.plant_commitment[i]

    def plant_ramp_up_rule(model,i):
        return model.plant_production[i] - model.plant_initial_power[i] <= model.plant_ramp_up_rate[i]

    def plant_ramp_down_rule(model,i):
        return model.plant_initial_power[i] - model.plant_production[i] <= model.plant_ramp_down_rate[i]

    def power_balance_rule(model):
        demand = sum(model.load_consumption[i] for i in model.loads)
        plant_production = pyo.summation(model.plant_production)
        wind_production = pyo.summation(model.wind_production)

        return (demand-plant_production-wind_production) == 0

    # Add the constraints to the model
    model.load_constraint = pyo.Constraint(model.loads, rule=consumption_rule)
    model.wind_production_constraint = pyo.Constraint(model.wind_farms, rule=wind_production_rule)
    model.plant_max_production_constraint = pyo.Constraint(model.plants, rule=plant_upper_limit_rule)
    model.plant_min_production_constraint = pyo.Constraint(model.plants, rule=plant_lower_limit_rule)
    model.plant_ramp_up_constraint = pyo.Constraint(model.plants, rule=plant_ramp_up_rule)
    model.plant_ramp_down_constraint = pyo.Constraint(model.plants, rule=plant_ramp_down_rule)
    model.plant_startup_transition_constraint = pyo.Constraint(model.plants, rule=plant_startup_transition_rule)
    model.plant_startup_initial_status_constraint = pyo.Constraint(model.plants, rule=plant_startup_initial_status_rule)
    model.plant_startup_commitment_constraint = pyo.Constraint(model.plants, rule=plant_startup_commitment_rule)
    model.power_balance_constraint = pyo.Constraint(rule=power_balance_rule)
    
    return model

def solve_model(model, solver_name="cplex_direct"):
    solver = SolverFactory(solver_name)
    results = solver.solve(model)

    if results.solver.termination_condition == TerminationCondition.optimal:
        print("Optimal solution found")
    else:
        print(f"Termination condition: {results.solver.termination_condition}")

    return results
