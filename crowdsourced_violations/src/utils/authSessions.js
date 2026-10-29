const crypto = require('crypto');
const AuthSession = require('../models/AuthSession');

function hashToken(token) {
  return crypto.createHash('sha256').update(token).digest('hex');
}

async function createSession(userId, token, expiresAt) {
  return AuthSession.create({
    userId,
    tokenHash: hashToken(token),
    expiresAt
  });
}

async function findSession(token) {
  return AuthSession.findOne({
    tokenHash: hashToken(token),
    expiresAt: { $gt: new Date() }
  }).select('+tokenHash');
}

async function deleteSession(token) {
  await AuthSession.deleteOne({ tokenHash: hashToken(token) });
}

module.exports = { createSession, findSession, deleteSession };
