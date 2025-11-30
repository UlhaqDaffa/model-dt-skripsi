"""
Rate limiting middleware for FastAPI.
Implements rate limiting using slowapi.
"""
import time
import logging
from collections import defaultdict
from typing import Callable
from fastapi import Request, HTTPException, status
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response
from src.config import RATE_LIMIT_PER_MINUTE

logger = logging.getLogger(__name__)


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    Rate limiting middleware using token bucket algorithm.
    Tracks requests per IP address.
    """
    
    def __init__(self, app, requests_per_minute: int = RATE_LIMIT_PER_MINUTE):
        super().__init__(app)
        self.requests_per_minute = requests_per_minute
        self.requests = defaultdict(list)  # IP -> list of request timestamps
        self.cleanup_interval = 60  # Clean up old entries every 60 seconds
        self.last_cleanup = time.time()
    
    def _cleanup_old_entries(self):
        """Remove request timestamps older than 1 minute."""
        current_time = time.time()
        if current_time - self.last_cleanup < self.cleanup_interval:
            return
        
        cutoff_time = current_time - 60  # 1 minute ago
        
        for ip in list(self.requests.keys()):
            # Filter out old timestamps
            self.requests[ip] = [
                ts for ts in self.requests[ip] 
                if ts > cutoff_time
            ]
            # Remove IP if no recent requests
            if not self.requests[ip]:
                del self.requests[ip]
        
        self.last_cleanup = current_time
    
    def _get_client_ip(self, request: Request) -> str:
        """Extract client IP address from request."""
        # Check for forwarded IP (if behind proxy)
        forwarded = request.headers.get("X-Forwarded-For")
        if forwarded:
            return forwarded.split(",")[0].strip()
        
        # Check for real IP header
        real_ip = request.headers.get("X-Real-IP")
        if real_ip:
            return real_ip
        
        # Fallback to direct client
        if request.client:
            return request.client.host
        
        return "unknown"
    
    def _is_rate_limited(self, ip: str) -> bool:
        """
        Check if IP has exceeded rate limit.
        
        Returns:
            True if rate limited, False otherwise
        """
        current_time = time.time()
        cutoff_time = current_time - 60  # 1 minute ago
        
        # Filter out old timestamps
        self.requests[ip] = [
            ts for ts in self.requests[ip] 
            if ts > cutoff_time
        ]
        
        # Check if limit exceeded
        if len(self.requests[ip]) >= self.requests_per_minute:
            return True
        
        # Add current request timestamp
        self.requests[ip].append(current_time)
        return False
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Process request with rate limiting."""
        # Skip rate limiting for health check endpoint
        if request.url.path == "/api/health":
            return await call_next(request)
        
        # Cleanup old entries periodically
        self._cleanup_old_entries()
        
        # Get client IP
        client_ip = self._get_client_ip(request)
        
        # Check rate limit
        if self._is_rate_limited(client_ip):
            logger.warning(f"Rate limit exceeded for IP: {client_ip}")
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded: {self.requests_per_minute} requests per minute. Please try again later."
            )
        
        # Process request
        response = await call_next(request)
        return response


def setup_rate_limiting(app, requests_per_minute: int = None):
    """
    Setup rate limiting middleware for FastAPI app.
    
    Args:
        app: FastAPI application instance
        requests_per_minute: Optional custom rate limit. Defaults to config value.
    """
    if requests_per_minute is None:
        requests_per_minute = RATE_LIMIT_PER_MINUTE
    
    app.add_middleware(RateLimitMiddleware, requests_per_minute=requests_per_minute)
    logger.info(f"Rate limiting enabled: {requests_per_minute} requests per minute")

