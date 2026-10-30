function errorHandler(error, _req, res, _next) {
  if (error.code === 'LIMIT_FILE_SIZE') {
    return res.status(400).json({ message: 'Evidence must be 5 MB or smaller' });
  }

  if (error.message === 'Evidence must be a JPEG, PNG, or WebP image') {
    return res.status(400).json({ message: error.message });
  }

  if (error.name === 'ValidationError') {
    return res.status(400).json({
      message: 'Validation failed',
      errors: Object.values(error.errors).map((item) => item.message)
    });
  }

  if (error.code === 11000) {
    return res.status(409).json({ message: 'A record with that value already exists' });
  }

  console.error(error);
  return res.status(500).json({ message: 'Internal server error' });
}

module.exports = errorHandler;
