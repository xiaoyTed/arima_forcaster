from . import run
import asyncio

def main():
    """Main entry point for the package."""
    asyncio.run(run.main())

# Optionally expose other important items at package level
__all__ = ['main']