from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import config, errors, paths
from .adc import close_adc, get_adc
from .cover import close_cover, get_cover
from .filing import close_filing, get_filing
from .focus import get_focus_cal
from .guide_camera import close_guide_camera, get_guide_camera
from .jobs import manager as job_manager
from .lease import state as lease
from .lifecycle import system
from .routers import (
    acquire_science_target,
    adc,
    camera,
    control,
    cover,
    dev,
    focus,
    guide_calibration,
    guide_camera,
    jobs,
    lamps,
    optics_calibration,
    resolve,
    shutter,
    slit,
    status,
    telescope,
)
from .routers import (
    config as config_router,
)
from .routers import (
    system as system_router,
)
from .shutter import close_shutter, get_shutter
from .slit import close_slit, get_slit
from .telescope import close_telescope, get_telescope


@asynccontextmanager
async def lifespan(app: FastAPI):
    # TODO: initialise broker, solver
    paths.require_root()
    config.require_consistent_broker()
    get_guide_camera()
    get_shutter()
    get_slit()
    get_cover()
    get_adc()
    get_focus_cal()
    get_telescope()
    get_filing().start()
    if config.get().autostart:
        await system.startup()
    yield
    close_filing()
    await close_guide_camera()
    await close_shutter()
    await close_slit()
    await close_cover()
    await close_adc()
    await close_telescope()


def create_app() -> FastAPI:
    app = FastAPI(title="WILDS Control", version="0.1.0", lifespan=lifespan)

    errors.install(app)
    lease.on_holder_change(job_manager.handover)  # queued jobs are dropped at handover

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(camera.router)
    app.include_router(guide_camera.router)
    app.include_router(guide_calibration.router)
    app.include_router(optics_calibration.router)
    app.include_router(shutter.router)
    app.include_router(telescope.router)
    app.include_router(resolve.router)
    app.include_router(cover.router)
    app.include_router(config_router.router)
    app.include_router(system_router.router)
    app.include_router(status.router)
    app.include_router(control.router)
    app.include_router(jobs.router)
    app.include_router(acquire_science_target.router)
    app.include_router(slit.router)
    app.include_router(lamps.router)
    app.include_router(adc.router)
    app.include_router(focus.router)
    app.include_router(dev.router)  # refuses itself unless opmode is development

    return app
