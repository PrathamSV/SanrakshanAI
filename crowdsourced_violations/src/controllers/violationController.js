const Violation = require('../models/Violation');
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const sharp = require('sharp');

const uploadsDirectory = path.resolve(__dirname, '..', '..', 'uploads');
const MAX_EVIDENCE_BYTES = 5 * 1024 * 1024;
const supportedImageFormats = {
  jpeg: { mimetype: 'image/jpeg', extension: 'jpg' },
  png: { mimetype: 'image/png', extension: 'png' },
  webp: { mimetype: 'image/webp', extension: 'webp' }
};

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
  let evidence;
  let evidencePath;

  if (req.file) {
    if (!req.file.buffer || req.file.size > MAX_EVIDENCE_BYTES) {
      return res.status(400).json({ message: 'Evidence must be 5 MB or smaller' });
    }

    let imageMetadata;
    try {
      imageMetadata = await sharp(req.file.buffer).metadata();
    } catch (_error) {
      return res.status(400).json({ message: 'Evidence is not a valid image' });
    }

    const format = supportedImageFormats[imageMetadata.format];
    if (!format) {
      return res.status(400).json({ message: 'Evidence must be a JPEG, PNG, or WebP image' });
    }

    const filename = `${crypto.randomUUID()}.${format.extension}`;
    evidencePath = path.join(uploadsDirectory, filename);
    const normalizedImage = sharp(req.file.buffer).rotate();
    const output = format.extension === 'jpg'
      ? normalizedImage.jpeg()
      : format.extension === 'png'
        ? normalizedImage.png()
        : normalizedImage.webp();

    try {
      await output.toFile(evidencePath);
    } catch (error) {
      await fs.promises.unlink(evidencePath).catch((cleanupError) => {
        if (cleanupError.code !== 'ENOENT') console.error(cleanupError);
      });
      throw error;
    }
    evidence = {
      filename,
      originalName: req.file.originalname,
      mimetype: format.mimetype,
      path: `/uploads/${filename}`
    };
  }

  try {
    const violation = await Violation.create({
      ...report,
      location: { type: 'Point', coordinates },
      reportedBy: req.user.id,
      ...(evidence ? { evidence } : {})
    });
    return res.status(201).json({ violation });
  } catch (error) {
    if (evidencePath) {
      await fs.promises.unlink(evidencePath).catch((cleanupError) => {
        if (cleanupError.code !== 'ENOENT') console.error(cleanupError);
      });
    }
    throw error;
  }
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

  if (violation.evidence?.filename) {
    const evidencePath = path.resolve(uploadsDirectory, violation.evidence.filename);
    if (!evidencePath.startsWith(`${uploadsDirectory}${path.sep}`)) {
      return res.status(500).json({ message: 'Stored evidence path is invalid' });
    }
    try {
      await fs.promises.unlink(evidencePath);
    } catch (error) {
      if (error.code !== 'ENOENT') {
        console.error(error);
        return res.status(500).json({ message: 'Could not remove report evidence' });
      }
    }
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
