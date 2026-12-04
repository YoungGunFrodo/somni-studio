"""REST routes, one module per area."""
from . import (connections, devices, engine, gpu, graph, jobs, listen, mind, model, settings, sleep, speech, teacher,
               workspace)

ROUTERS = (graph.router, engine.router, settings.router, model.router, sleep.router, connections.router,
           devices.router, speech.router, listen.router, gpu.router, jobs.router, mind.router,
           teacher.router, workspace.router)
