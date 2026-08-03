import asyncio
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import niquests

logger = logging.getLogger(__name__)


default_urlmap = {
    "dcgm_exporter": "http://localhost:9400",
    "slurm_exporter": "http://localhost:9798",
}


@dataclass(kw_only=True, eq=False)
class Runner:
    simulators: dict[str, str] = field(default_factory=dict)
    urlmap: dict[str, str] = field(default_factory=dict)
    filemap: dict[str, str] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)
    timeout: float = 10

    def __post_init__(self):
        self.urlmap = {**default_urlmap, **self.urlmap}

    async def exec(self, cmd, *args, env=None, **kwargs):
        env = {**self.env, **(env or {}), **os.environ}
        cmd = self.simulators.get(cmd, cmd) or "__no_command"
        return await asyncio.create_subprocess_exec(*cmd.split(), *args, env=env, **kwargs)

    async def get(self, name, path, headers=None, **query_params):
        """GET ``path`` on the service registered as ``name`` in ``urlmap``.

        Returns the response, or None if the service is not configured, cannot be
        reached, or answers with an error status, so that callers can treat any of
        these as "this source is unavailable" and fall back to another one. The
        latter two cases are logged as warnings.
        """
        base = self.urlmap.get(name, None)
        if not base:
            return None
        url = f"{base.rstrip('/')}/{path.lstrip('/')}"
        try:
            async with niquests.AsyncSession() as session:
                response = await session.get(
                    url,
                    headers=headers,
                    params={k: v for k, v in query_params.items() if v is not None},
                    timeout=self.timeout,
                )
        except niquests.RequestException as exc:
            logger.warning("GET %s (%s) failed: %s", url, name, exc)
            return None
        if not response.ok:
            logger.warning(
                "GET %s (%s) returned status %s %s",
                url,
                name,
                response.status_code,
                response.reason,
            )
            return None
        return response

    async def read(self, pth) -> str:
        if pth in self.filemap:
            return self.filemap[pth]
        return Path(pth).read_text()

    def slurm_job_id(self) -> str | None:
        """The Slurm job id this runner's environment (or the real process env) is scoped to."""
        return self.env.get("SLURM_JOB_ID") or os.environ.get("SLURM_JOB_ID")
