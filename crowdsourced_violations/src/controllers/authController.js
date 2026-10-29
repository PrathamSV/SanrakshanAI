const bcrypt = require('bcryptjs');
const jwt = require('jsonwebtoken');
const User = require('../models/User');
const { createSession, deleteSession } = require('../utils/authSessions');

async function createToken(userId) {
  const token = jwt.sign({ userId }, process.env.JWT_SECRET, { expiresIn: '7d' });
  const payload = jwt.decode(token);
  await createSession(userId, token, new Date(payload.exp * 1000));
  return token;
}

async function register(req, res) {
  const { name, email, password } = req.body;

  if (!name || !email || !password || password.length < 6) {
    return res.status(400).json({
      message: 'Name, email, and a password of at least 6 characters are required'
    });
  }

  const normalizedEmail = email.trim().toLowerCase();
  const existingUser = await User.findOne({ email: normalizedEmail });

  if (existingUser) {
    return res.status(409).json({ message: 'Email is already registered' });
  }

  const passwordHash = await bcrypt.hash(password, 12);
  const user = await User.create({ name, email: normalizedEmail, passwordHash });

  return res.status(201).json({
    user,
    token: await createToken(user.id)
  });
}

async function login(req, res) {
  const { email, password } = req.body;
  const user = await User.findOne({ email: email?.trim().toLowerCase() }).select('+passwordHash');

  if (!user || !(await bcrypt.compare(password || '', user.passwordHash))) {
    return res.status(401).json({ message: 'Invalid email or password' });
  }

  return res.json({
    user,
    token: await createToken(user.id)
  });
}

function currentUser(req, res) {
  return res.json({ user: req.user });
}

async function logout(req, res) {
  await deleteSession(req.authToken);
  return res.json({ message: 'Logged out successfully' });
}

module.exports = { register, login, currentUser, logout };
