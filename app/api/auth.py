import hmac

from fastapi import Header, HTTPException, Request


async def require_api_key(request: Request, x_api_key: str = Header(default="")):
    keys = request.app.state.container.settings.api_key_list
    if not any(hmac.compare_digest(x_api_key, k) for k in keys):
        raise HTTPException(status_code=401, detail="UNAUTHORIZED")
