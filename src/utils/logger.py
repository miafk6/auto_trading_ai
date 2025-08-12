import logging
import sys
from pathlib import Path
from datetime import datetime
import json

def setup_logger(name: str, level: str = "INFO", log_file: str = None) -> logging.Logger:
    """Setup logger with consistent formatting"""
    
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))
    
    # Avoid duplicate handlers
    if logger.handlers:
        return logger
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file:
        log_path = Path("logs")
        log_path.mkdir(exist_ok=True)
        
        file_handler = logging.FileHandler(log_path / log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger

class PipelineLogger:
    """Enhanced logging for pipeline operations"""
    
    def __init__(self, name: str):
        self.logger = setup_logger(name)
        self.start_time = None
        self.step_times = {}
    
    def start_operation(self, operation_name: str):
        """Start timing an operation"""
        self.start_time = datetime.now()
        self.logger.info(f"Starting {operation_name}")
    
    def step_completed(self, step_name: str, details: dict = None):
        """Log step completion with timing"""
        if self.start_time:
            elapsed = (datetime.now() - self.start_time).total_seconds()
            self.step_times[step_name] = elapsed
            
            msg = f"Step completed: {step_name} ({elapsed:.2f}s)"
            if details:
                msg += f" - {details}"
            
            self.logger.info(msg)
    
    def operation_completed(self, operation_name: str):
        """Log operation completion"""
        if self.start_time:
            total_time = (datetime.now() - self.start_time).total_seconds()
            self.logger.info(f"Operation completed: {operation_name} ({total_time:.2f}s)")
            self.logger.info(f"Step breakdown: {json.dumps(self.step_times, indent=2)}")