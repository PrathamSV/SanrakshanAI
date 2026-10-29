const jwt = require('jsonwebtoken');
const User = require('../models/User');
const { findSession } = require('../utils/authSessions');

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
    const session = await findSession(token);
    if (!session || session.userId.toString() !== payload.userId) {
      return next();
    }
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
