import pulp

def optimize_inventory(forecast, initial_stock=50):

    items = len(forecast)

    model = pulp.LpProblem("InventoryOptimization", pulp.LpMinimize)

    order = pulp.LpVariable.dicts("order", range(items), lowBound=0)

    model += pulp.lpSum(order[i] for i in range(items))

    for i in range(items):
        model += initial_stock + order[i] >= forecast[i]

    model.solve()

    return [order[i].value() for i in range(items)]
