import { promises as fs } from "node:fs";
import os from "node:os";
import path from "node:path";

import express, { type NextFunction, type Request, type Response } from "express";
import multer from "multer";

import {
  GeminiQuotaExceededError,
  getGeminiImageService,
} from "./services/gemini-image.service.js";

const app = express();
const port = Number(process.env.PORT ?? 3000);
const upload = multer({
  dest: path.join(os.tmpdir(), "gemini-image-uploads"),
  limits: {
    fileSize: 10 * 1024 * 1024,
    files: 2,
  },
});

app.use(express.json());
app.use("/generated", express.static(path.resolve(process.cwd(), "src", "public", "generated")));

app.get("/health", (_req: Request, res: Response) => {
  res.json({ ok: true });
});

app.post(
  "/api/gemini/compose-json",
  async (req: Request, res: Response, next: NextFunction) => {
    try {
      const { roomImagePath, productImagePath, spatialInstruction } = req.body as {
        roomImagePath?: string;
        productImagePath?: string;
        spatialInstruction?: string;
      };

      if (!roomImagePath || !productImagePath || !spatialInstruction) {
        res.status(400).json({
          message:
            "roomImagePath, productImagePath y spatialInstruction son obligatorios.",
        });
        return;
      }

      const imageUrl = await getGeminiImageService().composeRoomWithProduct(
        roomImagePath,
        productImagePath,
        spatialInstruction,
      );

      res.status(201).json({ imageUrl });
    } catch (error) {
      next(error);
    }
  },
);

app.post(
  "/api/gemini/compose",
  upload.fields([
    { name: "roomImage", maxCount: 1 },
    { name: "productImage", maxCount: 1 },
  ]),
  async (req: Request, res: Response, next: NextFunction) => {
    const files = req.files as
      | {
          roomImage?: Express.Multer.File[];
          productImage?: Express.Multer.File[];
        }
      | undefined;

    const roomFile = files?.roomImage?.[0];
    const productFile = files?.productImage?.[0];
    const spatialInstruction = req.body.spatialInstruction as string | undefined;

    if (!roomFile || !productFile || !spatialInstruction) {
      await cleanupUploadedFiles([roomFile?.path, productFile?.path]);
      res.status(400).json({
        message:
          "roomImage, productImage y spatialInstruction son obligatorios.",
      });
      return;
    }

    try {
      const imageUrl = await getGeminiImageService().composeRoomWithProduct(
        roomFile.path,
        productFile.path,
        spatialInstruction,
      );

      res.status(201).json({ imageUrl });
    } catch (error) {
      next(error);
    } finally {
      await cleanupUploadedFiles([roomFile.path, productFile.path]);
    }
  },
);

app.use(
  (error: unknown, _req: Request, res: Response, _next: NextFunction) => {
    if (error instanceof GeminiQuotaExceededError) {
      res.setHeader("Retry-After", Math.ceil(error.retryAfterMs / 1000));
      res.status(error.statusCode).json({
        message: error.message,
        retryAfterMs: error.retryAfterMs,
      });
      return;
    }

    if (error instanceof multer.MulterError) {
      res.status(400).json({
        message: `Error de upload: ${error.message}`,
      });
      return;
    }

    const message =
      error instanceof Error ? error.message : "Error interno inesperado.";

    res.status(500).json({ message });
  },
);

app.listen(port, () => {
  console.log(`Server listening on http://localhost:${port}`);
});

async function cleanupUploadedFiles(paths: Array<string | undefined>): Promise<void> {
  await Promise.all(
    paths
      .filter((value): value is string => Boolean(value))
      .map(async (filePath) => {
        try {
          await fs.unlink(filePath);
        } catch {
          // Ignore temp cleanup failures.
        }
      }),
  );
}
