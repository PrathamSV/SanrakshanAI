const Violation = require('../models/Violation');
const fs = require('fs');
const path = require('path');

function parseCoordinates(location) {
  if (typeof location === 'string') {
    try {
      location = JSON.parse(location);
    } catch (_error) {
      return null;
    }
  }
  if (!location || !Array.isArray(location.coordinates)) {
    return null;
  }

  const coordinates = location.coordinates.map(Number);
  if (
    coordinates.length !== 2 ||
    coordinates.some((coordinate) => !Number.isFinite(coordinate)) ||
    coordinates[0] < -180 ||
    coordinates[0] > 180 ||
    coordinates[1] < -90 ||
    coordinates[1] > 90
  ) {
    return null;
  }

  return coordinates;
}

async function listViolations(req, res) {
  const filter = {};
  const { category, mine } = req.query;

  if (category) filter.category = category;
  if (mine === 'true') {
    if (!req.user) {
      return res.status(401).json({ message: 'Authentication required for personal reports' });
    }
    filter.reportedBy = req.user.id;
  }

  const violations = await Violation.find(filter)
    .populate('reportedBy', 'name')
    .sort({ createdAt: -1 });

  return res.json({ violations });
}

async function getViolation(req, res) {
  const violation = await Violation.findById(req.params.id).populate('reportedBy', 'name');

  if (!violation) {
    return res.status(404).json({ message: 'Violation not found' });
  }

  return res.json({ violation });
}

async function getViolationEvidence(req, res) {
  const violation = await Violation.findById(req.params.id).select('evidence');
  if (!violation || !violation.evidence?.filename) {
    return res.status(404).json({ message: 'Evidence not found' });
  }

  const uploadsDirectory = path.resolve(__dirname, '..', '..', 'uploads');
  const evidencePath = path.resolve(uploadsDirectory, violation.evidence.filename);
  if (!evidencePath.startsWith(`${uploadsDirectory}${path.sep}`) || !fs.existsSync(evidencePath)) {
    return res.status(404).json({ message: 'Evidence file not found' });
  }

  res.type(violation.evidence.mimetype || 'application/octet-stream');
  return res.sendFile(evidencePath);
}

async function createViolation(req, res) {
  const coordinates = parseCoordinates(req.body.location || {
    coordinates: [req.body['location[coordinates][0]'], req.body['location[coordinates][1]']]
  });
  if (!coordinates) {
    return res.status(400).json({ message: 'A valid location is required' });
  }

  const allowedFields = ['title', 'description', 'category', 'address', 'observedAt'];
  const report = Object.fromEntries(allowedFields.filter((field) => req.body[field] !== undefined).map((field) => [field, req.body[field]]));
  const violation = await Violation.create({
    ...report,
    location: { type: 'Point', coordinates },
    reportedBy: req.user.id,
    ...(req.file ? {
      evidence: {
        filename: req.file.filename,
        originalName: req.file.originalname,
        mimetype: req.file.mimetype,
        path: `/uploads/${req.file.filename}`
      }
    } : {})
  });

  return res.status(201).json({ violation });
}

async function updateViolation(req, res) {
  const violation = await Violation.findById(req.params.id);

  if (!violation) {
    return res.status(404).json({ message: 'Violation not found' });
  }

  if (violation.reportedBy.toString() !== req.user.id) {
    return res.status(403).json({ message: 'You can update only your own reports' });
  }

  const allowedFields = ['title', 'description', 'category', 'address', 'observedAt'];
  for (const field of allowedFields) {
    if (req.body[field] !== undefined) violation[field] = req.body[field];
  }

  if (req.body.location !== undefined) {
    const coordinates = parseCoordinates(req.body.location);
    if (!coordinates) {
      return res.status(400).json({ message: 'A valid location is required' });
    }
    violation.location = { type: 'Point', coordinates };
  }

  await violation.save();
  return res.json({ violation });
}

async function deleteViolation(req, res) {
  const violation = await Violation.findById(req.params.id);

  if (!violation) {
    return res.status(404).json({ message: 'Violation not found' });
  }

  if (violation.reportedBy.toString() !== req.user.id) {
    return res.status(403).json({ message: 'You can delete only your own reports' });
  }

  await violation.deleteOne();
  return res.status(204).send();
}

module.exports = {
  listViolations,
  getViolation,
  getViolationEvidence,
  createViolation,
  updateViolation,
  deleteViolation
};
