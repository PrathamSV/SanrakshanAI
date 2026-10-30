const jwt = require('jsonwebtoken');
const User = require('../models/User');
const { findSession } = require('../utils/authSessions');

async function requireAuth(req, res, next) {
  const authorization = req.headers.authorization;
  const token = authorization && authorization.startsWith('Bearer ')
    ? authorization.slice(7)
    : null;

  if (!token) {
    return res.status(401).json({ message: 'Authentication required' });
  }

  try {
    const payload = jwt.verify(token, process.env.JWT_SECRET);
    const session = await findSession(token);
    if (!session || session.userId.toString() !== payload.userId) {
      return res.status(401).json({ message: 'Invalid or expired session' });
    }
    const user = await User.findById(payload.userId);

    if (!user) {
      return res.status(401).json({ message: 'User no longer exists' });
    }

    req.user = user;
    req.authToken = token;
    return next();
  } catch (error) {
    return res.status(401).json({ message: 'Invalid or expired token' });
  }
}

module.exports = requireAuth;
