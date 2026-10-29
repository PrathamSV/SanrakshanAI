const jwt = require('jsonwebtoken');
const User = require('../models/User');

async function optionalAuth(req, _res, next) {
  const authorization = req.headers.authorization;
  const token = authorization && authorization.startsWith('Bearer ')
    ? authorization.slice(7)
    : null;

  if (!token) {
    return next();
  }

  try {
    const payload = jwt.verify(token, process.env.JWT_SECRET);
    const user = await User.findById(payload.userId);
    if (user) {
      req.user = user;
    }
  } catch (_error) {
    // Public listing remains available when an optional token is invalid.
  }

  return next();
}

module.exports = optionalAuth;
