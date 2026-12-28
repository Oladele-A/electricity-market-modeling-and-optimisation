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

hour = get_hour()

def build_model():
    set_demand_bid_price()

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

def solve_model(model, solver_name="cplex_direct", verbose=True):
    solver = SolverFactory(solver_name)
    results = solver.solve(model)

    if results.solver.termination_condition == TerminationCondition.optimal:
        if verbose:
            print("Optimal solution found")
    else:
        print(f"Termination condition: {results.solver.termination_condition}")

    return results

def evaluate_results(model):
    display(f"Social Welfare is: {model.social_welfare():.2f}")

    # The following dictionaries can be returned and used to create a df.
    # Then, the df can be used to evaluate the models result.
    # Conversely, use the shorter get_values() or extract_values() method in pyomo

    wind_supply = {
        i:model.wind_production[i]()
        for i in model.wind_farms
    }
   
    plant_supply = {
        i:model.plant_production[i]()
        for i in model.plants
    }

    demand = system_demand.loc[hour].item()

    load_demand = {
        i:demand*model.system_load_share[i]/100
        for i in model.loads
    }

    cleared_demand = {
        i:model.load_consumption[i]()
        for i in model.loads
    }

    # return {
    #     "wind_supply": wind_supply,
    #     "plant_supply": plant_supply,
    #     "load_demand": load_demand,
    #     "cleared_demand": cleared_demand
    # }

    display(f"Total wind supply = {sum(wind_supply.values()):.2f} MW")
    display(f"Total conventional plant supply = {sum(plant_supply.values()):.2f} MW")
    display(f"Given system demand for hour {hour} is {demand:.2f}")
    display(f"The sum of demand at all nodes is {sum(load_demand.values()):.2f}")
    display(f"The total cleared demand is {sum(cleared_demand.values()):.2f}")

def extract_wind_result(model):
    wind_supply = pd.DataFrame({
        "wind_capacity": model.wind_capacity.extract_values(),
        "wind_availability": model.wind_availability.extract_values(),
        "wind_production": model.wind_production.get_values()
    })

    wind_supply['wind_available_output'] = wind_supply['wind_capacity'] * wind_supply['wind_availability']

    return wind_supply

def extract_plant_results(model):
    plant_supply = pd.DataFrame({
        "plant_supply": model.plant_production.get_values(),
        "commitment": model.plant_commitment.get_values(),
        "startup": model.plant_startup.get_values(),
        "initial_status": model.plant_initial_status.extract_values(),
        "offer_price": model.plant_day_ahead_offer_price.extract_values()
    })

    return plant_supply

def extract_load_results(model):
    cleared_demand = pd.DataFrame({
        "cleared_demand": model.load_consumption.get_values()
    })

    return cleared_demand

def fix_binary_variable(model:pyo.ConcreteModel):
    cloned_model = model.clone()

    for plant in cloned_model.plants:
        cloned_model.plant_commitment[plant].fix(round(model.plant_commitment[plant].value))
        cloned_model.plant_startup[plant].fix(round(model.plant_startup[plant].value))

    return cloned_model

def get_dual(model):
    lp_model = fix_binary_variable(model)

    lp_model.dual = pyo.Suffix(direction=Suffix.IMPORT)
    pyo.TransformationFactory('core.relax_integer_vars').apply_to(lp_model)
    solve_model(lp_model, verbose=False)

    dual_price = lp_model.dual[lp_model.power_balance_constraint]

    return dual_price
