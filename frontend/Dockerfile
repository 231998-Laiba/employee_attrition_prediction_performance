# Frontend image: Angular HR console (RetainIQ)
# 1. Start from a small official Node.js image
FROM node:20-alpine

# 2. Work inside /app in the container
WORKDIR /app

# 3. Install npm packages first (Docker caches this step)
COPY package*.json ./
RUN npm install

# 4. Copy the Angular source code
COPY . .

# 5. The Angular dev server listens on port 4200
EXPOSE 4200

# 6. Start Angular. 0.0.0.0 = reachable from outside the container.
#    proxy.docker.json forwards /api calls to the "backend" container.
CMD ["npx", "ng", "serve", "--host", "0.0.0.0", "--port", "4200", "--proxy-config", "proxy.docker.json"]
