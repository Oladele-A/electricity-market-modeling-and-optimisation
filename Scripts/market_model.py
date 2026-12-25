import numpy as np
import pandas as pd
from IPython.display import display

import pyomo.environ as pyo
from pyomo.environ import SolverFactory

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

def objective_rule(bid_price, load_consumption,
                   day_ahead_offer_price, plant_production,
                   startup_cost, plant_startup,
                   production_cost, wind_production
                   ):
    
    demand_payment = pyo.sum_product(bid_price, load_consumption)

    plant_power_cost = pyo.sum_product(day_ahead_offer_price, plant_production)

    plant_startup_cost = pyo.sum_product(startup_cost, plant_startup)

    wind_power_cost = pyo.sum_product(production_cost, wind_production)
    

    return demand_payment - plant_power_cost - plant_startup_cost - wind_power_cost

def build_model():
    set_demand_bid_price()
    hour = get_hour()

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
    model.social_welfare = pyo.Objective(
        rule=objective_rule(
            model.bid_price, model.load_consumption,
            model.day_ahead_offer_price, model.plant_production,
            model.startup_cost, model.plant_startup,
            model.production_cost, model.wind_production
        ),
        sense=pyo.maximize
    )

    return model

