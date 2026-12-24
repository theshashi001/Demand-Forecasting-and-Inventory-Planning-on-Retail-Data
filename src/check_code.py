import model_lightgbm
import inspect

print("Loaded from:", model_lightgbm.__file__)
print()
print("FUNCTION BODY:")
print(inspect.getsource(model_lightgbm.train_lightgbm))
