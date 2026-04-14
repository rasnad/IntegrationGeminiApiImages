import { randomUUID } from "node:crypto";
import { promises as fs } from "node:fs";
import path from "node:path";

import { GoogleGenAI } from "@google/genai";
import sharp from "sharp";

interface Placement {
  x: number;
  y: number;
  width: number;
  height: number;
}

interface PreparedImage {
  base64: string;
  mimeType: "image/jpeg" | "image/png";
  width: number;
  height: number;
}

export class GeminiQuotaExceededError extends Error {
  public readonly statusCode = 429;

  constructor(
    message = "Limite de cuota alcanzado, reintente en 60 segundos",
    public readonly retryAfterMs = 60_000,
  ) {
    super(message);
    this.name = "GeminiQuotaExceededError";
  }
}

export class GeminiImageService {
  private static readonly MAX_IMAGE_SIZE = 1024;
  private static readonly DEFAULT_MODEL = "gemini-2.5-flash-image";
  private static readonly OUTPUT_DIR = path.resolve(
    process.cwd(),
    "src",
    "public",
    "generated",
  );

  private readonly ai: GoogleGenAI;
  private readonly model: string;

  constructor() {
    if (!process.env.GEMINI_API_KEY) {
      throw new Error("Falta la variable de entorno GEMINI_API_KEY.");
    }

    this.ai = new GoogleGenAI({
      apiKey: process.env.GEMINI_API_KEY,
    });
    this.model =
      process.env.GEMINI_IMAGE_MODEL ?? GeminiImageService.DEFAULT_MODEL;
  }

  public async composeRoomWithProduct(
    roomImagePath: string,
    productImagePath: string,
    spatialInstruction: string,
  ): Promise<string> {
    try {
      const [roomImage, productImage] = await Promise.all([
        this.readAndOptimizeImage(roomImagePath),
        this.readAndOptimizeImage(productImagePath),
      ]);

      const placement = this.resolvePlacementFromSpatialInstruction(
        spatialInstruction,
        roomImage.width,
        roomImage.height,
        productImage.width,
        productImage.height,
      );

      const maskBuffer = await this.generateInpaintingMask(
        roomImage.width,
        roomImage.height,
        placement,
      );

      const response = await this.ai.models.generateContent({
        model: this.model,
        contents: [
          {
            role: "user",
            parts: [
              {
                text: this.buildPrompt(spatialInstruction),
              },
              {
                inlineData: {
                  mimeType: roomImage.mimeType,
                  data: roomImage.base64,
                },
              },
              {
                inlineData: {
                  mimeType: "image/png",
                  data: maskBuffer.toString("base64"),
                },
              },
              {
                inlineData: {
                  mimeType: productImage.mimeType,
                  data: productImage.base64,
                },
              },
            ],
          },
        ],
        config: {
          responseModalities: ["IMAGE"],
        },
      });

      const imagePart = this.extractImagePart(response);
      if (!imagePart?.inlineData?.data) {
        throw new Error("Gemini no devolvio una imagen generada.");
      }

      const outputMimeType =
        imagePart.inlineData.mimeType === "image/jpeg"
          ? "image/jpeg"
          : "image/png";
      const outputExtension =
        outputMimeType === "image/jpeg" ? ".jpg" : ".png";

      await fs.mkdir(GeminiImageService.OUTPUT_DIR, { recursive: true });

      const fileName = `gemini-room-${Date.now()}-${randomUUID()}${outputExtension}`;
      const outputPath = path.join(GeminiImageService.OUTPUT_DIR, fileName);

      await fs.writeFile(
        outputPath,
        Buffer.from(imagePart.inlineData.data, "base64"),
      );

      return path.posix.join("/generated", fileName);
    } catch (error) {
      if (this.isQuotaError(error)) {
        const retryAfterMs = this.getRetryAfterMs(error);

        // In free tier, respect Retry-After when available; otherwise wait 60s before retrying.
        throw new GeminiQuotaExceededError(
          "Limite de cuota alcanzado, reintente en 60 segundos",
          retryAfterMs,
        );
      }

      throw error;
    }
  }

  private buildPrompt(spatialInstruction: string): string {
    return [
      "You are an interior design AI. Your task is to perform inpainting.",
      "I will provide three images:",
      "1. A room (Base Image).",
      "2. A black and white mask (Inpainting Mask).",
      "3. A furniture piece (Reference Image).",
      `Place the exact furniture from the reference image within the white area of the mask, corresponding to the ${spatialInstruction} of the room.`,
      "Match the room perspective, scale, lighting, reflections, and shadows realistically.",
      "Preserve the furniture design, colors, materials, and proportions from the reference image.",
      "Do not alter any area covered by the black part of the mask.",
      "Return only the edited room as a realistic image.",
    ].join(" ");
  }

  private async readAndOptimizeImage(imagePath: string): Promise<PreparedImage> {
    const inputBuffer = await fs.readFile(imagePath);
    const metadata = await sharp(inputBuffer).rotate().metadata();

    const resized = sharp(inputBuffer)
      .rotate()
      .resize({
        width: GeminiImageService.MAX_IMAGE_SIZE,
        height: GeminiImageService.MAX_IMAGE_SIZE,
        fit: "inside",
        withoutEnlargement: true,
      });

    const usePng = metadata.hasAlpha === true;
    const optimizedBuffer = usePng
      ? await resized.png({ compressionLevel: 9 }).toBuffer()
      : await resized.jpeg({ quality: 82, mozjpeg: true }).toBuffer();

    const optimizedMetadata = await sharp(optimizedBuffer).metadata();
    const mimeType: PreparedImage["mimeType"] = usePng
      ? "image/png"
      : "image/jpeg";

    if (!optimizedMetadata.width || !optimizedMetadata.height) {
      throw new Error(`No se pudo leer metadata de la imagen: ${imagePath}`);
    }

    return {
      base64: optimizedBuffer.toString("base64"),
      mimeType,
      width: optimizedMetadata.width,
      height: optimizedMetadata.height,
    };
  }

  private async generateInpaintingMask(
    width: number,
    height: number,
    placement: Placement,
  ): Promise<Buffer> {
    const svg = `
      <svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">
        <rect width="${width}" height="${height}" fill="#000000" />
        <rect
          x="${placement.x}"
          y="${placement.y}"
          width="${placement.width}"
          height="${placement.height}"
          fill="#FFFFFF"
        />
      </svg>
    `;

    return sharp({
      create: {
        width,
        height,
        channels: 3,
        background: "#000000",
      },
    })
      .composite([
        {
          input: Buffer.from(svg),
          top: 0,
          left: 0,
        },
      ])
      .png()
      .toBuffer();
  }

  private resolvePlacementFromSpatialInstruction(
    spatialInstruction: string,
    roomWidth: number,
    roomHeight: number,
    productWidth: number,
    productHeight: number,
  ): Placement {
    const normalizedInstruction = spatialInstruction.trim().toLowerCase();
    const marginX = Math.round(roomWidth * 0.06);
    const marginY = Math.round(roomHeight * 0.06);
    const maxPlacementWidth = Math.round(roomWidth * 0.34);
    const maxPlacementHeight = Math.round(roomHeight * 0.34);
    const aspectRatio =
      productWidth > 0 && productHeight > 0
        ? productWidth / productHeight
        : 1;

    let targetWidth = maxPlacementWidth;
    let targetHeight = Math.round(targetWidth / aspectRatio);

    if (targetHeight > maxPlacementHeight) {
      targetHeight = maxPlacementHeight;
      targetWidth = Math.round(targetHeight * aspectRatio);
    }

    const horizontalCenter = Math.round((roomWidth - targetWidth) / 2);
    const verticalCenter = Math.round((roomHeight - targetHeight) / 2);

    let x = horizontalCenter;
    let y = verticalCenter;

    if (normalizedInstruction.includes("left")) {
      x = marginX;
    }
    if (normalizedInstruction.includes("right")) {
      x = roomWidth - targetWidth - marginX;
    }
    if (normalizedInstruction.includes("top")) {
      y = marginY;
    }
    if (normalizedInstruction.includes("bottom")) {
      y = roomHeight - targetHeight - marginY;
    }
    if (normalizedInstruction.includes("center")) {
      x = horizontalCenter;
      y = verticalCenter;
    }

    if (
      normalizedInstruction === "left" ||
      normalizedInstruction === "middle left"
    ) {
      x = marginX;
      y = verticalCenter;
    }

    if (
      normalizedInstruction === "right" ||
      normalizedInstruction === "middle right"
    ) {
      x = roomWidth - targetWidth - marginX;
      y = verticalCenter;
    }

    if (normalizedInstruction === "top") {
      x = horizontalCenter;
      y = marginY;
    }

    if (normalizedInstruction === "bottom") {
      x = horizontalCenter;
      y = roomHeight - targetHeight - marginY;
    }

    return {
      x: Math.max(0, Math.min(x, roomWidth - targetWidth)),
      y: Math.max(0, Math.min(y, roomHeight - targetHeight)),
      width: Math.max(1, targetWidth),
      height: Math.max(1, targetHeight),
    };
  }

  private extractImagePart(response: unknown): { inlineData?: { data?: string; mimeType?: string } } | undefined {
    if (!response || typeof response !== "object") {
      return undefined;
    }

    const typedResponse = response as {
      parts?: Array<{
        inlineData?: {
          data?: string;
          mimeType?: string;
        };
      }>;
      candidates?: Array<{
        content?: {
          parts?: Array<{
            inlineData?: {
              data?: string;
              mimeType?: string;
            };
          }>;
        };
      }>;
    };

    const topLevelPart = typedResponse.parts?.find((part) => part.inlineData?.data);
    if (topLevelPart) {
      return topLevelPart;
    }

    return typedResponse.candidates
      ?.flatMap((candidate) => candidate.content?.parts ?? [])
      .find((part) => part.inlineData?.data);
  }

  private isQuotaError(error: unknown): boolean {
    if (!error || typeof error !== "object") {
      return false;
    }

    const typedError = error as {
      status?: number;
      code?: number;
      message?: string;
    };

    return (
      typedError.status === 429 ||
      typedError.code === 429 ||
      typedError.message?.includes("429") === true ||
      typedError.message?.includes("RESOURCE_EXHAUSTED") === true
    );
  }

  private getRetryAfterMs(error: unknown): number {
    if (!error || typeof error !== "object") {
      return 60_000;
    }

    const typedError = error as {
      response?: {
        headers?:
          | {
              get?: (name: string) => string | null;
              ["retry-after"]?: string;
            }
          | Record<string, string | undefined>;
      };
    };

    const retryAfterHeader =
      typedError.response?.headers &&
      "get" in typedError.response.headers &&
      typeof typedError.response.headers.get === "function"
        ? typedError.response.headers.get("retry-after")
        : typedError.response?.headers?.["retry-after"];

    const retryAfterSeconds = Number(retryAfterHeader);
    return Number.isFinite(retryAfterSeconds) && retryAfterSeconds > 0
      ? retryAfterSeconds * 1000
      : 60_000;
  }
}

let geminiImageService: GeminiImageService | undefined;

export function getGeminiImageService(): GeminiImageService {
  geminiImageService ??= new GeminiImageService();
  return geminiImageService;
}
